"""Stage 3 tests use a fresh database and the real pinned offline BGE model."""

import json
from copy import deepcopy

import numpy as np
import pytest

from chunking.budget import Budget, REVISION
from indexing import store
from indexing.encoder import Encoder, check_vectors
from indexing.pipeline import build
from indexing.snapshot import DEFAULT_INPUT, check_record, load_snapshot


@pytest.fixture(scope="module")
def snapshot():
    return load_snapshot(DEFAULT_INPUT, Budget())


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    directory = tmp_path_factory.mktemp("stage3")
    report = build(storage=directory)
    assert report == json.loads((directory / "indexing_report.json").read_bytes())
    return directory / "chroma", report


def test_persistent_vectors_and_exact_membership(index, snapshot):
    path, report = index
    assert report["expected_count"] == report["actual_count"] == 542
    assert report["status"] == "verified" and report["errors"] == []
    assert report["revision"] == REVISION
    assert report["truncated_inputs"] == 0 and report["token_sequences_verified"] == 542
    assert report["max_passage_tokens"] == 232
    held = {
        json.loads(line)["chunk_id"]
        for line in (DEFAULT_INPUT / "quarantined.jsonl").read_bytes().splitlines()
    }
    with store.client(path) as db:
        col = store.collection(db)
        assert col.configuration_json["hnsw"]["space"] == "cosine"
        result = col.get(include=["embeddings", "documents", "metadatas"])
        assert set(result["ids"]) == {r["chunk_id"] for r in snapshot}
        assert len(held) == 506 and held.isdisjoint(result["ids"])
        vectors = result["embeddings"]
        assert vectors.shape == (542, 384) and np.isfinite(vectors).all()
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        expected = {r["chunk_id"]: r for r in snapshot}
        for i, cid in enumerate(result["ids"]):
            stored = result["metadatas"][i]
            assert stored["index_eligible"] is True
            assert store.unpack(cid, result["documents"][i], stored) == expected[cid]


def test_smoke_hits_are_citable(index, snapshot):
    _, report = index
    expected = {r["chunk_id"]: r for r in snapshot}
    results = report["smoke_tests"]
    assert len(results) == 6 and report["smoke_summary"]["document_at_1"] == 6
    # Related FAQs can rank above the target section. Keep both metrics honest.
    for result in results:
        hits = result["hits"]
        assert hits[0]["source"]["source_filename"] == result["expected_file"]
        assert len(hits) == 3
        matches = [
            h["source"]["source_filename"] == result["expected_file"]
            and h["source"]["section_number"] == result["expected_section"]
            for h in hits
        ]
        assert result["top_1_match"] == matches[0]
        assert result["top_3_match"] == any(matches)
    assert {r["expected_file"] for r in results} == {f"sample_{i}.pdf" for i in range(1, 7)}
    for result in results:
        for hit in result["hits"]:
            row = expected[hit["chunk_id"]]
            assert row["source_evidence"] == hit["source_evidence"]
            assert hit["source"]["pages"] == row["metadata"]["pages"]


def test_repeated_upserts_and_scoped_cleanup(tmp_path, snapshot):
    rows = snapshot[:3]
    vectors = np.eye(3, 384, dtype=np.float32)
    with store.client(tmp_path) as db:
        other = db.create_collection("other_collection", embedding_function=None)
        other.add(ids=["keep"], embeddings=vectors[:1])
        store.synchronize(db, rows, vectors)
        result = store.synchronize(db, rows, vectors)
        assert result == {"previous_count": 3, "removed_stale_ids": 0}
        assert store.collection(db).count() == 3
        result = store.synchronize(db, rows[:2], vectors[:2])
        assert result["removed_stale_ids"] == 1
        assert store.verify(store.collection(db), rows[:2], vectors[:2]) == 2
        assert other.get(include=[])["ids"] == ["keep"]


def test_foreign_collection_is_never_adopted(tmp_path, snapshot):
    with store.client(tmp_path) as db:
        other = db.create_collection(store.COLLECTION, embedding_function=None)
        v = np.eye(1, 384, dtype=np.float32)
        other.add(ids=["untouched"], embeddings=v)
        with pytest.raises(ValueError, match="foreign"):
            store.synchronize(db, snapshot[:1], v)
        assert other.get(include=[])["ids"] == ["untouched"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("index_eligible", False),
        ("index_eligible", 1),
        ("evidence_status", "quarantined"),
        ("audit_flag_ids", ["unsafe"]),
        ("issue_types", ["unverified_unit"]),
    ],
)
def test_ineligible_metadata_fails_closed(snapshot, key, value):
    row = deepcopy(snapshot[0])
    row["metadata"][key] = value
    with pytest.raises(ValueError, match="Ineligible"):
        check_record(row, Budget())


def test_changed_snapshot_never_reaches_encoder(tmp_path, monkeypatch):
    directory = tmp_path / "input"
    directory.mkdir()
    for file in DEFAULT_INPUT.glob("*.json*"):
        (directory / file.name).write_bytes(file.read_bytes())
    path = directory / "eligible.jsonl"
    path.write_bytes(
        path.read_bytes().replace(b'"index_eligible": true', b'"index_eligible": false', 1)
    )
    monkeypatch.setattr(Encoder, "__init__", lambda *a: pytest.fail("unexpected encoder call"))
    out = tmp_path / "storage"
    with pytest.raises(ValueError, match="checksum mismatch"):
        build(directory, out)
    report = json.loads((out / "indexing_report.json").read_bytes())
    assert report["status"] == "failed" and report["errors"]
    assert not (out / "chroma").exists()


def test_truncation_is_rejected_before_inference():
    encoder = Encoder.__new__(Encoder)
    encoder.budget = Budget()
    encoder.batch_size = 8
    with pytest.raises(ValueError, match="truncate"):
        encoder.encode(["policy " * 511])


def test_invalid_vectors_are_rejected():
    for bad in (np.zeros((1, 384)), np.ones((1, 20)), np.full((1, 384), np.nan)):
        with pytest.raises(ValueError):
            check_vectors(bad, 1)
