"""Package a verified private serving snapshot locally. Never upload it."""

import hashlib
import json
from pathlib import Path
import sys
import zipfile
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chunking.budget import Budget
from indexing.snapshot import DEFAULT_INPUT, MANIFEST, SERVING, ROOT
from indexing.encoder import prepare_model, CACHE, MODEL_FILES
from retrieval import rerank
from retrieval.index import open_index, DEFAULT_STORAGE, inventory


def redacted(path):
    for line in path.read_bytes().splitlines():
        r = json.loads(line)
        if path.name == "quarantined.jsonl":
            row = dict(chunk_id=r["chunk_id"], metadata=dict(index_eligible=False))
        else:
            row = {k: r[k] for k in ("flag_id", "direct_chunk_ids", "related_chunk_ids")}
        yield json.dumps(row, sort_keys=True).encode() + b"\n"


def main():
    prepare_model()
    rerank.prepare()
    files = inventory(DEFAULT_STORAGE / "chroma")
    expected = {
        "chroma.sqlite3",
        "data_level0.bin",
        "header.bin",
        "length.bin",
        "link_lists.bin",
        "index_metadata.pickle",
    }
    if len(files) != len(expected) or {f.name for f in files} != expected:
        raise ValueError("Review unexpected index files")
    target = ROOT / "storage" / (uuid4().hex + ".rag.zip")
    with open_index(Budget()), zipfile.ZipFile(target, "x", compression=zipfile.ZIP_STORED) as z:
        for name in MANIFEST:
            path = DEFAULT_INPUT / name
            data = b"".join(redacted(path)) if name in SERVING else path.read_bytes()
            if hashlib.sha256(data).hexdigest() != SERVING.get(name, MANIFEST[name]):
                raise ValueError("Changed evidence")
            z.writestr(path.relative_to(ROOT).as_posix(), data)
        paths = [
            DEFAULT_STORAGE / "indexing_report.json",
            *(DEFAULT_STORAGE / "chroma" / k for k in files),
            *(CACHE / k for k in MODEL_FILES),
            *(rerank.CACHE / k for k in rerank.DIGESTS),
        ]
        for path in paths:
            z.write(path, path.relative_to(ROOT))
        if inventory(DEFAULT_STORAGE / "chroma") != files:
            raise ValueError("Index changed during packaging")
    with target.open("rb") as f:
        print(target.name, hashlib.file_digest(f, "sha256").hexdigest())


if __name__ == "__main__":
    main()
