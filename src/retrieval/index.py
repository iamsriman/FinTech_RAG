"""Validate the reviewed data and open an isolated read-only search session."""

import hashlib
import json
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from chunking.budget import Budget, MODEL, REVISION
from indexing import store
from indexing.encoder import DIM, QUERY_PREFIX, check_vectors
from indexing.pipeline import DEFAULT_STORAGE
from indexing.snapshot import DEFAULT_INPUT, EXPECTED, MANIFEST, ROOT, load_snapshot

OUTPUT = ROOT / "storage/stage4"
# Sorted ID + float32 vector pairs from the verified Stage 3 collection.
# Independent of Chroma's internal ordering, SQLite pages and HNSW layout.
VECTOR_SHA256 = "a68deed42c0ea0cc95861ad1228ae2d428366f55f3e369e040e7d4e67ebb6130"


def validate_report(report, budget):
    required = {
        "status": "verified",
        "errors": [],
        "model": MODEL,
        "revision": REVISION,
        "collection": store.COLLECTION,
        "dimensions": DIM,
        "distance": "cosine",
        "normalized": True,
        "token_limit": budget.limit,
        "query_prefix": QUERY_PREFIX,
        "truncated_inputs": 0,
        "expected_sha256": MANIFEST,
        "expected_count": EXPECTED,
        "actual_count": EXPECTED,
        "verified_eligible": EXPECTED,
        "token_sequences_verified": EXPECTED,
        "excluded_quarantined": 506,
        "mapped_flags": 751,
    }
    for key, expected in required.items():
        if type(report.get(key)) is not type(expected) or report[key] != expected:
            raise ValueError(f"Stage 3 report mismatch for {key}")


def fingerprint(vectors):
    digest = hashlib.sha256()
    for cid in sorted(vectors):
        digest.update(cid.encode("ascii"))
        digest.update(np.asarray(vectors[cid], dtype="<f4").tobytes())
    return digest.hexdigest()


def validate_collection(col, rows):
    data = col.get(include=["embeddings"])
    if (
        len(rows) != EXPECTED
        or len(data["ids"]) != EXPECTED
        or set(data["ids"]) != {row["chunk_id"] for row in rows}
    ):
        raise ValueError("Unexpected, missing or duplicated Chroma IDs")
    vectors = dict(zip(data["ids"], check_vectors(data["embeddings"], EXPECTED), strict=True))
    if fingerprint(vectors) != VECTOR_SHA256:
        raise ValueError("Stage 3 vector fingerprint mismatch")
    store.verify(col, rows, [vectors[r["chunk_id"]] for r in rows])
    return vectors


def inventory(path):
    if not (path / "chroma.sqlite3").is_file():
        raise ValueError("Missing persistent Stage 3 index")
    files = {}
    for item in path.rglob("*"):
        if item.is_symlink() or item.is_junction():
            raise ValueError("Unexpected filesystem link in index")
        if item.is_file():
            with item.open("rb") as stream:
                files[item.relative_to(path)] = hashlib.file_digest(stream, "sha256").digest()
    hnsw = {
        "data_level0.bin",
        "header.bin",
        "length.bin",
        "link_lists.bin",
        "index_metadata.pickle",
    }
    if not any(
        all(p.parent / filename in files for filename in hnsw)
        for p in files
        if p.name == "data_level0.bin"
    ):
        raise ValueError("Missing persistent HNSW data")
    return files


@contextmanager
def _workspace():
    # On Windows, Chroma's native SQLite pool can release its final handle
    # shortly after Client.close(). Retry only the private copy's cleanup.
    tmp = TemporaryDirectory(dir=OUTPUT, prefix="read-", delete=False)
    try:
        yield Path(tmp.name)
    finally:
        for attempt in range(21):
            try:
                tmp.cleanup()
                break
            except PermissionError:
                if attempt == 20:
                    raise
                time.sleep(0.1)


@contextmanager
def open_index(budget: Budget, storage=DEFAULT_STORAGE, snapshot=DEFAULT_INPUT):
    """PersistentClient may update SQLite on open. Never point it at the original."""
    report = json.loads((storage / "indexing_report.json").read_bytes())
    validate_report(report, budget)
    rows = load_snapshot(snapshot, budget)
    source = storage / "chroma"
    before = inventory(source)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with _workspace() as tmp:
        work = tmp / "chroma"
        shutil.copytree(source, work, copy_function=shutil.copyfile)
        if inventory(work) != before or inventory(source) != before:
            raise ValueError("Stage 3 changed during copy. Retry with the writer stopped.")
        with store.client(work) as db:
            col = store.collection(db)
            vectors = validate_collection(col, rows)
            yield col, {r["chunk_id"]: r for r in rows}, vectors
