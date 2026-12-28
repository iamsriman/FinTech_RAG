"""Pinned CPU cross-encoder. No remote code, model fallback or pair truncation."""

import hashlib
import math
from functools import lru_cache
from threading import Lock
from urllib.request import urlopen

from indexing.snapshot import ROOT
from .ranking import eligible

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
CACHE = ROOT / "storage" / MODEL.split("/")[-1]
DIGESTS = {
    "config.json": "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "special_tokens_map.json": "3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6",
    "model.safetensors": "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
}
LOCK = Lock()


def prepare(download=False):
    for name, digest in DIGESTS.items():
        path = CACHE / name
        if not path.exists() and download:
            with urlopen(
                f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", timeout=120
            ) as src:
                data = src.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Invalid reranker download")
            CACHE.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(data)
            del data
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                raise ValueError("Invalid reranker artifact")
    if {p.name for p in CACHE.iterdir()} != set(DIGESTS):
        raise ValueError("Unexpected files in reranker directory")


@lru_cache(maxsize=1)
def _load():
    prepare()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(
        str(CACHE), local_files_only=True, trust_remote_code=False
    )
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            str(CACHE), local_files_only=True, use_safetensors=True, trust_remote_code=False
        )
        .cpu()
        .eval()
    )
    return tokenizer, model


def get_model():
    with LOCK:
        return _load()


class PairTooLong(ValueError):
    pass


def pair_text(hit):
    if hit["metadata"]["content_type"] == "faq":
        # Keep the full primary pair and title. Audit-routing appendices and
        # repeated reference labels are poor measures of question relevance.
        q, a = hit["source_evidence"][:2]
        return " ".join(
            (hit["metadata"]["document_title"], q["value"], a["value"].split(" [Reference ")[0])
        )
    return hit["embedding_text"]


def rerank(query, hits):
    import torch

    for hit in hits:
        eligible(hit)
    tokenizer, model = get_model()
    scores = []
    with torch.inference_mode():
        for i in range(0, len(hits), 8):
            batch = [pair_text(h) for h in hits[i : i + 8]]
            encoded = tokenizer(
                [query] * len(batch), batch, padding=True, truncation=False, return_tensors="pt"
            )
            if encoded["input_ids"].shape[1] > model.config.max_position_embeddings:
                raise PairTooLong("Shorten the question for the 512-token cross-encoder pair limit")
            scores.extend(model(**encoded).logits.flatten().tolist())
    if not all(map(math.isfinite, scores)):
        raise ValueError("Nonfinite cross-encoder score")
    out = [dict(h, rerank_score=s) for h, s in zip(hits, scores, strict=True)]
    out.sort(key=lambda h: -h["rerank_score"])
    for rank, item in enumerate(out, 1):
        item["rank"] = rank
    return out
