"""Stage 4 validation, exact provenance and unfiltered search on the real index."""

import json
from copy import deepcopy

import numpy as np
import pytest

from chunking.budget import Budget
from indexing.encoder import QUERY_PREFIX
from indexing.pipeline import DEFAULT_STORAGE
from indexing.snapshot import DEFAULT_INPUT
from indexing.store import pack
from retrieval.evaluation import load_cases, score
from retrieval.index import inventory, validate_report, validate_collection
from retrieval.search import (
    check_limits,
    clean_query,
    get_encoder,
    make_context,
    session,
    verified_hits,
)


@pytest.fixture(scope="module")
def retriever():
    before = inventory(DEFAULT_STORAGE / "chroma")
    with session() as search:
        yield search
    assert inventory(DEFAULT_STORAGE / "chroma") == before


@pytest.fixture(scope="module")
def original():
    return {
        r["chunk_id"]: r
        for r in map(json.loads, (DEFAULT_INPUT / "eligible.jsonl").read_bytes().splitlines())
    }


@pytest.fixture(scope="module")
def budget():
    return Budget()


def test_only_whitespace_changes(budget):
    text = "  UPI\t₹1,00,000.50   vs  3.49% APR?\n  e-NACH  T+2 "
    assert clean_query(text, budget) == "UPI ₹1,00,000.50 vs 3.49% APR? e-NACH T+2"


@pytest.mark.parametrize("bad", [None, "", "   \t\r\n", "abc\x00", "x" * 4097])
def test_invalid_inputs(bad, budget):
    with pytest.raises(ValueError):
        clean_query(bad, budget)


def test_prefix_and_special_tokens_count(budget):
    n = budget.limit - budget.count(QUERY_PREFIX)
    text = " ".join(["payment"] * n)
    assert budget.count(QUERY_PREFIX + text) == budget.limit
    assert clean_query(text, budget) == text
    with pytest.raises(ValueError, match="tokens"):
        clean_query(text + " payment", budget)


def test_limit_validation():
    for limits in [(0, 1), (543, 4), (1, 0), (True, 5), (3, 543)]:
        with pytest.raises(ValueError):
            check_limits(*limits)


def test_query_encoder_uses_exact_instruction_once(retriever):
    encoder = get_encoder()
    assert encoder is retriever.encoder is get_encoder()
    query = "What is the TDS rate if PAN is missing?"
    actual = encoder.encode([query], queries=True)
    expected = encoder.encode([QUERY_PREFIX + query])
    assert actual.shape == (1, 384)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(np.linalg.norm(actual), 1, atol=1e-5)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_ranked_candidates_context_and_exclusions(retriever, original):
    # Preserve the Stage 4 baseline contract, including the exact top-five order.
    result = retriever.retrieve(
        "What happens when I close an FD within 7 days?", mode="semantic", diverse=False
    )
    hits = result["candidates"]
    assert len(hits) == len({h["chunk_id"] for h in hits}) == 15
    assert hits[0]["metadata"]["source_filename"] == "sample_1.pdf"
    held = {
        json.loads(line)["chunk_id"]
        for line in (DEFAULT_INPUT / "quarantined.jsonl").read_bytes().splitlines()
    }
    assert len(held) == 506 and held.isdisjoint(retriever._rows)
    assert set(retriever._rows) == set(original)
    assert [h["cosine_distance"] for h in hits] == sorted(h["cosine_distance"] for h in hits)
    for i, hit in enumerate(hits, 1):
        assert hit["rank"] == i
        assert hit["cosine_distance"] + hit["cosine_similarity"] == pytest.approx(1)
        assert hit["metadata"]["index_eligible"] is True
        assert hit["chunk_id"] not in held
        assert all(hit[k] == v for k, v in original[hit["chunk_id"]].items())
    context = result["context"]
    assert context["sufficiency"] == "not_assessed"
    assert list(context["sources"]) == ["S1", "S2", "S3", "S4", "S5"]
    for key, src in context["sources"].items():
        match = hits[int(key[1:]) - 1]
        assert all(src[k] == match[k] for k in src)
    assert json.loads(json.dumps(result)) == result


def test_custom_limits_and_whole_faq(retriever, original):
    result = retriever.retrieve("Can I cancel a completed UPI payment?", top_k=3, context_k=8)
    assert len(result["candidates"]) == len(result["context"]["sources"]) == 3
    assert any(c["metadata"]["content_type"] == "faq" for c in result["candidates"])
    for source in result["context"]["sources"].values():
        assert source["source_evidence"] == original[source["chunk_id"]]["source_evidence"]


def test_dedup_keeps_table_rows_and_physical_pages(original):
    table = next(
        r
        for r in original.values()
        if r["metadata"]["content_type"] == "table" and len(r["metadata"]["pages"]) > 1
    )
    other = next(r for r in original.values() if r["metadata"]["content_type"] == "faq")
    hits = [dict(table, rank=1), dict(table, rank=2), dict(other, rank=3)]
    sources = make_context(hits, 5)["sources"]
    assert list(sources) == ["S1", "S2"]
    assert sources["S1"]["source_evidence"] == table["source_evidence"]
    assert sources["S1"]["metadata"]["table_id"] == table["metadata"]["table_id"]
    assert sources["S2"]["chunk_id"] == other["chunk_id"]


def test_report_and_incomplete_database_fail_closed(tmp_path, budget):
    report = json.loads((DEFAULT_STORAGE / "indexing_report.json").read_bytes())
    for key, invalid in (
        ("revision", "wrong"),
        ("status", "failed"),
        ("actual_count", 541),
        ("expected_sha256", {}),
        ("distance", "l2"),
        ("normalized", 1),
    ):
        with pytest.raises(ValueError, match=key):
            validate_report({**report, key: invalid}, budget)
    with pytest.raises(ValueError):
        inventory(tmp_path / "missing")
    assert not list(tmp_path.iterdir())


def test_swapped_vectors_and_incomplete_membership_fail_closed(retriever):
    rows = list(retriever._rows.values())
    data = retriever._collection.get(include=["embeddings"])

    class Changed:
        def get(self, **kwargs):
            return data

    data["embeddings"] = np.roll(data["embeddings"], 1, axis=0)
    with pytest.raises(ValueError, match="fingerprint"):
        validate_collection(Changed(), rows)
    data["ids"].pop()
    with pytest.raises(ValueError, match="IDs"):
        validate_collection(Changed(), rows)


def test_reject_unknown_ids_and_ineligible_or_modified_hits(original):
    cid, row = next(iter(original.items()))
    vector = np.eye(1, 384)[0]
    data = {
        "ids": [[cid]],
        "distances": [[0.0]],
        "metadatas": [[pack(row)]],
        "documents": [[row["embedding_text"]]],
    }
    for key, value in (
        ("ids", "unknown"),
        ("documents", "changed"),
        ("distances", 0.7),
        ("metadatas", dict(pack(row), index_eligible=False)),
    ):
        changed = deepcopy(data)
        changed[key][0][0] = value
        with pytest.raises(ValueError):
            verified_hits(changed, original, {cid: vector}, vector, 1)


def test_unanswerable_does_not_certify_evidence(retriever):
    result = retriever.retrieve("What is today's GBP to INR exchange rate?", top_k=2, context_k=1)
    assert len(result["context"]["sources"]) == 1
    assert result["context"]["sufficiency"] == "not_assessed"


def test_evaluation_split_alternatives_and_partial_recall():
    cases, _ = load_cases()
    assert len(cases) == 40
    assert sum(c["status"] == "answerable" for c in cases) == 32
    groups = [["a", "b"], ["c"]]
    ranked = ["irrelevant", "b", "a", "c"]
    assert score(groups, ranked, 1)["hit"] == 0
    assert score(groups, ranked, 3) == {"hit": 1, "recall": 0.5, "mrr": 0.5, "complete": 0}
    assert score(groups, ranked, 4)["complete"] == 1
