"""Build and verify the offline Stage 3 index, then run six unfiltered queries."""

import json
import time
from uuid import uuid4

from chunking.budget import Budget, MODEL, REVISION
from . import store
from .encoder import DIM, Encoder, QUERY_PREFIX, prepare_model
from .snapshot import DEFAULT_INPUT, EXPECTED, MANIFEST, ROOT, load_snapshot

DEFAULT_STORAGE = ROOT / "storage/stage3"
QUESTIONS = (
    ("sample_1.pdf", "2", "What penalty applies if I liquidate a fixed deposit prematurely?"),
    ("sample_2.pdf", "3", "How do I dispute an incorrect or duplicate merchant debit?"),
    ("sample_3.pdf", "2", "How is my initial credit card limit assigned and increased?"),
    ("sample_4.pdf", "1", "Does the digital savings account require a minimum average balance?"),
    ("sample_5.pdf", "2", "What age and citizenship are required for a personal loan?"),
    ("sample_6.pdf", "3", "What are the operating hours and prerequisites for video KYC?"),
)


def smoke_tests(col, encoder):
    vectors = encoder.encode([q for _, _, q in QUESTIONS], queries=True)
    data = col.query(
        query_embeddings=vectors, n_results=3, include=["documents", "metadatas", "distances"]
    )
    results = []
    for i, (filename, section, question) in enumerate(QUESTIONS):
        hits = []
        for j, cid in enumerate(data["ids"][i]):
            row = store.unpack(cid, data["documents"][i][j], data["metadatas"][i][j])
            meta = row["metadata"]
            hits.append(
                {
                    "chunk_id": cid,
                    "cosine_distance": data["distances"][i][j],
                    "matches_target": (meta["source_filename"], meta["section_number"])
                    == (filename, section),
                    "source": {
                        k: meta[k]
                        for k in (
                            "source_filename",
                            "document_title",
                            "section_number",
                            "section_heading",
                            "subsection_heading",
                            "pages",
                            "content_type",
                            "faq_id",
                            "table_id",
                        )
                    },
                    "source_evidence": row["source_evidence"],
                }
            )
        results.append(
            {
                "question": question,
                "expected_file": filename,
                "expected_section": section,
                "top_1_document": bool(hits and hits[0]["source"]["source_filename"] == filename),
                "top_1_match": bool(hits and hits[0]["matches_target"]),
                "top_3_match": any(h["matches_target"] for h in hits),
                "hits": hits,
            }
        )
    return results


def build(directory=DEFAULT_INPUT, storage=DEFAULT_STORAGE, batch_size=8, download=False):
    start = time.perf_counter()
    storage.mkdir(parents=True, exist_ok=True)
    path = storage / "chroma"
    report = {
        "status": "failed",
        "errors": [],
        "expected_count": EXPECTED,
        "actual_count": None,
        "model": MODEL,
        "revision": REVISION,
        "dimensions": DIM,
        "normalized": True,
        "device": "cpu",
        "batch_size": batch_size,
        "distance": "cosine",
        "collection": store.COLLECTION,
        "query_prefix": QUERY_PREFIX,
        "smoke_tests": [],
        "input_directory": str(directory.resolve()),
        "expected_sha256": MANIFEST,
    }
    try:
        prepare_model(download)
        budget = Budget()
        rows = load_snapshot(directory, budget)
        report.update(
            verified_eligible=len(rows),
            excluded_quarantined=506,
            mapped_flags=751,
            token_limit=budget.limit,
            max_passage_tokens=max(r["metadata"]["token_count"] for r in rows),
        )
        encoder = Encoder(budget, batch_size)
        encoding_start = time.perf_counter()
        vectors = encoder.encode([r["embedding_text"] for r in rows])
        report.update(
            embedding_seconds=round(time.perf_counter() - encoding_start, 3),
            token_sequences_verified=len(rows),
            truncated_inputs=0,
        )
        with store.client(path) as db:
            report.update(store.synchronize(db, rows, vectors))
        with store.client(path) as db:
            col = store.collection(db)
            report["actual_count"] = store.verify(col, rows, vectors)
            report["smoke_tests"] = smoke_tests(col, encoder)
        report["smoke_summary"] = {
            "questions": len(QUESTIONS),
            "document_at_1": sum(t["top_1_document"] for t in report["smoke_tests"]),
            "section_at_1": sum(t["top_1_match"] for t in report["smoke_tests"]),
            "section_in_top_3": sum(t["top_3_match"] for t in report["smoke_tests"]),
        }
        report["status"] = "verified"
    except Exception as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
        raise
    finally:
        report["processing_seconds"] = round(time.perf_counter() - start, 3)
        temp = storage / f".report-{uuid4().hex}.tmp"
        temp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(storage / "indexing_report.json")
    return report
