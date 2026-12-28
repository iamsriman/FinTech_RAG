"""Pinned, offline-by-default CPU inference for Stage 3."""

import hashlib
import os
import shutil
from urllib.request import urlopen
from uuid import uuid4

import numpy as np

from chunking.budget import CACHE, DIGESTS, MODEL, REVISION

DIM = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MODEL_FILES = {
    **DIGESTS,
    "model.safetensors": "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad",
    "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
    "1_Pooling/config.json": "d1caf60c96f5fba2157c0c26b76d80818fad6cf0b8eb5e73ec372ff9818eba5c",
    "config_sentence_transformers.json": "940d5f50db195fa6e5e6a4f122c095f77880de259d74b14a65779ed48bdd7c56",
    "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def verify_file(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected BGE file checksum: {path}")


def prepare_model(download=False):
    for name, digest in MODEL_FILES.items():
        path = CACHE / name
        if path.is_file():
            verify_file(path, digest)
            continue
        if not download:
            raise FileNotFoundError(f"Missing {path}. Run build_index.py --download-model")
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f".{uuid4().hex}.part")
        try:
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with urlopen(url, timeout=120) as src, temp.open("xb") as out:
                shutil.copyfileobj(src, out)
            verify_file(temp, digest)
            temp.rename(path)
        finally:
            temp.unlink(missing_ok=True)


def check_vectors(vectors, count):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.shape != (count, DIM) or not np.isfinite(vectors).all():
        raise ValueError("Expected finite 384-dimensional vectors")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5, rtol=0):
        raise ValueError("Embeddings must have unit length")
    return vectors


class Encoder:
    def __init__(self, budget, batch_size=8):
        if not 1 <= batch_size <= 32:
            raise ValueError("Use a CPU batch size between 1 and 32")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(min(2, torch.get_num_threads()))
        self.budget = budget
        self.batch_size = batch_size
        self.model = SentenceTransformer(
            str(CACHE), device="cpu", local_files_only=True, trust_remote_code=False
        )
        if self.model.max_seq_length != budget.limit or self.model.get_embedding_dimension() != DIM:
            raise ValueError("Unexpected BGE sequence length or embedding dimension")

    def encode(self, texts, *, queries=False):
        batches = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            if queries:
                batch = [QUERY_PREFIX + q for q in batch]
            expected = [self.budget.tokenizer.encode(text).ids for text in batch]
            if any(len(ids) > self.budget.limit for ids in expected):
                raise ValueError("Refusing to truncate BGE input")
            features = self.model.preprocess(batch)
            ids, mask = features["input_ids"], features["attention_mask"]
            if [row[m.bool()].tolist() for row, m in zip(ids, mask, strict=True)] != expected:
                raise ValueError(f"Tokenizer mismatch or truncation in batch at {start}")
            vectors = self.model.encode(
                batch,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
                device="cpu",
            )
            batches.append(check_vectors(vectors, len(batch)))
        return np.vstack(batches)
