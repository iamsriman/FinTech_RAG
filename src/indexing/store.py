"""Only the dedicated, owner-marked Stage 3 cosine collection is writable."""

import json

import numpy as np

from chunking.budget import MODEL, REVISION
from .encoder import DIM, check_vectors

COLLECTION = "fintech_stage3_bge_v1"
IDENTITY = {
    "owner": "fintech_rag.stage3.v1",
    "model": MODEL,
    "revision": REVISION,
    "dimensions": DIM,
}
CITATION_FIELDS = (
    "document_id",
    "document_title",
    "category",
    "source_filename",
    "source_sha256",
    "section_number",
    "section_heading",
    "page_start",
    "page_end",
    "content_type",
    "index_eligible",
    "evidence_status",
    "token_count",
)


def client(path):
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def collection(db, *, create=False):
    if create and COLLECTION not in {c.name for c in db.list_collections()}:
        return db.create_collection(
            COLLECTION,
            metadata=IDENTITY,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine", "sync_threshold": 100}},
        )
    col = db.get_collection(COLLECTION, embedding_function=None)
    if col.metadata != IDENTITY or col.configuration_json["hnsw"]["space"] != "cosine":
        raise ValueError("Refusing to modify a foreign or incompatible collection")
    return col


def pack(row):
    meta = row["metadata"]
    if meta["index_eligible"] is not True or meta["evidence_status"] != "unflagged":
        raise ValueError("Cannot store excluded evidence")
    return {
        **{key: meta[key] for key in CITATION_FIELDS},
        "metadata_json": json.dumps(meta, ensure_ascii=False, sort_keys=True),
        "source_evidence_json": json.dumps(row["source_evidence"], ensure_ascii=False),
    }


def unpack(cid, document, stored):
    return {
        "chunk_id": cid,
        "embedding_text": document,
        "metadata": json.loads(stored["metadata_json"]),
        "source_evidence": json.loads(stored["source_evidence_json"]),
    }


def synchronize(db, rows, vectors):
    vectors = check_vectors(vectors, len(rows))
    ids = [r["chunk_id"] for r in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Missing or duplicate index IDs")
    metadata = [pack(r) for r in rows]
    col = collection(db, create=True)
    before = set(col.get(include=[])["ids"])
    stale = sorted(before - set(ids))
    for start in range(0, len(rows), 64):
        sl = slice(start, start + 64)
        col.upsert(
            ids=ids[sl],
            embeddings=vectors[sl],
            metadatas=metadata[sl],
            documents=[r["embedding_text"] for r in rows[sl]],
        )
    if not set(ids) <= set(col.get(include=[])["ids"]):
        raise ValueError("Incomplete upsert, stale cleanup aborted")
    if stale:
        col.delete(ids=stale)
    return {"previous_count": len(before), "removed_stale_ids": len(stale)}


def verify(col, rows, vectors):
    """Check exact membership, provenance and embeddings after reopening on disk."""
    expected = {r["chunk_id"]: i for i, r in enumerate(rows)}
    if col.count() != len(rows) or set(col.get(include=[])["ids"]) != set(expected):
        raise ValueError("Persistent index ID mismatch")
    ids = list(expected)
    for start in range(0, len(rows), 64):
        batch = ids[start : start + 64]
        data = col.get(ids=batch, include=["documents", "metadatas", "embeddings"])
        if set(data["ids"]) != set(batch):
            raise ValueError("Incomplete index readback")
        saved = check_vectors(data["embeddings"], len(batch))
        for j, cid in enumerate(data["ids"]):
            i = expected[cid]
            meta = data["metadatas"][j]
            if meta != pack(rows[i]) or unpack(cid, data["documents"][j], meta) != rows[i]:
                raise ValueError(f"Source round-trip failed for {cid}")
            if not np.allclose(saved[j], vectors[i], atol=1e-5, rtol=0):
                raise ValueError(f"Vector round-trip failed for {cid}")
    return col.count()
