"""Pinned tokenizer only. No model weights, remote model code or document uploads."""

import hashlib
import json
from functools import lru_cache
from runtime_paths import ROOT
from urllib.request import urlopen

from tokenizers import Tokenizer

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
CACHE = ROOT / "storage" / MODEL.split("/")[-1]
DIGESTS = {
    "config.json": "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750",
    "tokenizer_config.json": "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
    "sentence_bert_config.json": "84e39fda68ccbff05bfa723ae9c0e70e23e2ec373b76e0f8c6e71af72a693cbf",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}


def load_files(directory, download):
    files = {}
    for name, expected in DIGESTS.items():
        path = directory / name
        if path.exists():
            data = path.read_bytes()
        elif download:
            with urlopen(
                f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", timeout=60
            ) as reply:
                data = reply.read()
        else:
            raise FileNotFoundError(f"{path} missing. Run create_chunks.py --download-tokenizer")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected tokenizer artifact: {name}")
        if not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        files[name] = data
    return files


class Budget:
    def __init__(self, directory=CACHE, download=False):
        files = load_files(directory, download)
        self.tokenizer = Tokenizer.from_str(files["tokenizer.json"].decode())
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.limit = min(
            json.loads(files["config.json"])["max_position_embeddings"],
            json.loads(files["tokenizer_config.json"])["model_max_length"],
            json.loads(files["sentence_bert_config.json"])["max_seq_length"],
        )
        self.target = min(450, self.limit)

    @lru_cache(maxsize=8192)
    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=True).ids)

    def describe(self):
        return {
            "model": MODEL,
            "revision": REVISION,
            "max_tokens": self.limit,
            "target_long_text": [300, self.target],
            "special_tokens": self.count(""),
            "truncation": False,
        }
