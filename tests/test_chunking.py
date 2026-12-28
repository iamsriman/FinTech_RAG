"""Stage 2 synthetic boundary tests and end-to-end local corpus checks."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from chunking.budget import Budget
from chunking.pipeline import build_document, run

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed"


@pytest.fixture(scope="module")
def budget():
    return Budget()


def paragraph(text, page=1, **extra):
    return {"type": "paragraph", "text": text, "page": page, **extra}


def fixture(*sections):
    body = []
    headings = []
    for number, blocks in enumerate(sections, 1):
        title = f"Section {number}: Test provision"
        body.append({"number": str(number), "heading": title, "page": 1, "blocks": blocks})
        headings.append(
            {"number": str(number), "body_heading": title, "body_page": 1, "status": "match"}
        )
    return {
        "schema_version": 2,
        "page_count": 5,
        "metadata": {
            "title": {"text": "Test handbook"},
            "document_code": {"text": "demo"},
            "classification": {"text": "Test terms"},
        },
        "source": {"filename": "demo.pdf", "sha256": "a" * 64},
        "checks": {
            "glyphs": [],
            "heading_audit": headings,
            "review_findings": {},
            "text_mismatch_pages": [],
            "table_cell_mismatches": [],
        },
        "table_of_contents": [{"text": "NEVER INDEX"}],
        "sections": body,
    }


def flag(reason="threshold_review", field="text", **location):
    return {
        "field": field,
        "start": 0,
        "end": 3,
        "reasons": [reason],
        "review_required": True,
        **location,
    }


def test_long_text_uses_full_budget_without_overlap(budget):
    assert budget.limit == 512 and budget.count("") == 2
    assert budget.count("limit " * 600) == 602
    blocks = [paragraph("benefit " * 77 + str(i)) for i in range(15)]
    records, _, _ = build_document(fixture(blocks, [paragraph("Separate.")]), budget)
    assert len(records) == 4
    assert [a["value"] for r in records[:-1] for a in r["source_evidence"]] == [
        b["text"] for b in blocks
    ]
    for r in records[:-1]:
        m = r["metadata"]
        assert m["section_number"] == "1"
        assert 300 <= m["token_count"] <= 450
        assert m["token_count"] == budget.count(r["embedding_text"])
    assert records[-1]["metadata"]["section_number"] == "2"
    assert "NEVER INDEX" not in str(records)


def test_subheading_and_exception_stay_with_condition(budget):
    doc = fixture(
        [
            paragraph("Intro."),
            {"type": "subheading", "subsection_number": "1.7", "text": "1.7 Threshold", "page": 1},
            paragraph("Waiver applies."),
            paragraph("Except for balances under ■40.", 2),
            paragraph("Separate service."),
        ]
    )
    rows, _, _ = build_document(doc, budget)
    assert len(rows) == 3
    assert rows[0]["metadata"]["index_eligible"] and rows[-1]["metadata"]["index_eligible"]
    r = rows[1]
    assert not r["metadata"]["index_eligible"]
    assert r["metadata"]["pages"] == [1, 2]
    assert r["metadata"]["parent_section"]["number"] == "1"
    assert "1.7 Threshold" in r["embedding_text"] and "Waiver applies." in r["embedding_text"]


def test_split_grid_preserves_context_pages_and_rows(budget):
    data = [["Band", "Monthly rate"], ["First", "3%"], ["Second", "■4"], ["Third", "5%"]]
    doc = fixture(
        [
            paragraph("Amounts by band:"),
            {"type": "table", "page": 1, "rows": data, "row_pages": [1, 1, 2, 2]},
            paragraph("Note: Only applies on renewal.", 3, type="footnote"),
        ]
    )
    rows, _, coverage = build_document(doc, budget)
    assert coverage["table"]["mixed"] == 1
    assert len({r["metadata"]["table_id"] for r in rows}) == 1
    assert [r["metadata"]["index_eligible"] for r in rows] == [True, False, True]
    for j, r in enumerate(rows):
        assert [a["value"] for a in r["source_evidence"]] == [
            "Amounts by band:",
            data[0],
            data[j + 1],
            "Note: Only applies on renewal.",
        ]
        assert r["metadata"]["page_end"] == 3
        assert "Monthly rate" in r["embedding_text"]


def test_long_table_and_unbreakable_row(budget):
    rows = [["Term", "Conditions"]] + [[str(i), "qualified " * 80] for i in range(10)]
    rows.append(["Final", "limit " * 600])
    result, _, _ = build_document(
        fixture([{"type": "table", "rows": rows, "page": 1, "row_pages": [1] * len(rows)}]), budget
    )
    assert len(result) > 2
    assert [a["value"] for c in result for a in c["source_evidence"][1:]] == rows[1:]
    assert all(c["metadata"]["token_count"] <= 512 for c in result[:-1])
    last = result[-1]["metadata"]
    assert last["token_count"] > 512 and not last["index_eligible"]
    assert "oversized_atomic_evidence" in last["issue_types"]


def test_overlength_faq_repeats_question_and_holds_all_parts(budget):
    answers = [paragraph("clause " * 150 + str(i), i + 1) for i in range(5)]
    doc = fixture(
        [{"type": "faq", "id": "Q045", "question": "Eligibility?", "page": 1, "answer": answers}]
    )
    chunks, _, _ = build_document(doc, budget)
    assert len(chunks) > 1
    assert [a["value"] for c in chunks for a in c["source_evidence"][1:]] == [
        a["text"] for a in answers
    ]
    assert all(
        "Q045: Eligibility?" in c["embedding_text"]
        and c["metadata"]["token_count"] <= 512
        and not c["metadata"]["index_eligible"]
        for c in chunks
    )


def test_clean_looking_duplicate_and_threshold_variants(budget):
    doc = fixture(
        [paragraph("Fee applies after renewal.", evidence_flags=[flag("period_conflict")])],
        [
            {
                "type": "faq",
                "id": "Q007",
                "page": 1,
                "question": "What is due?",
                "answer": [paragraph("Fee applies after renewal. [Reference record 2]", 2)],
            }
        ],
        [paragraph("Foreclosure costs vary.", evidence_flags=[flag()])],
        [
            {
                "type": "table",
                "page": 3,
                "rows": [["Fee", "Cost"], ["Foreclosure charge", "2%"]],
                "row_pages": [3, 3],
            }
        ],
    )
    doc["checks"]["review_findings"] = {"period_conflict": 1, "threshold_review": 1}
    chunks, flags, _ = build_document(doc, budget)
    assert all(not c["metadata"]["index_eligible"] for c in chunks)
    assert all(f["direct_chunk_ids"] and f["related_chunk_ids"] for f in flags)
    assert chunks[1]["metadata"]["section_number"] == "2"
    assert chunks[1]["metadata"]["faq_id"] == "Q007"
    assert chunks[3]["metadata"]["direct_flag_ids"] == []


def test_missing_metadata_and_unverified_heading_fail_closed(budget):
    doc = fixture([paragraph("Hello.", None)])
    del doc["metadata"]["classification"]
    rows, _, _ = build_document(doc, budget)
    m = rows[0]["metadata"]
    assert {"page", "category"} == set(m["unknown_fields"])
    assert not m["index_eligible"] and m["page_start"] is None
    doc["checks"]["heading_audit"][0]["body_page"] = None
    with pytest.raises(ValueError, match="Unverified"):
        build_document(doc, budget)


def test_invalid_audit_span_is_rejected(budget):
    doc = fixture([paragraph("Test", evidence_flags=[dict(flag(), end=100)])])
    with pytest.raises(ValueError, match="Invalid evidence"):
        build_document(doc, budget)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory, budget):
    directory = tmp_path_factory.mktemp("stage2")
    report = run(INPUT, directory, budget)

    def load(name):
        return [
            json.loads(s)
            for s in (directory / (name + ".jsonl")).read_text(encoding="utf8").splitlines()
        ]

    return directory, report, load("eligible"), load("quarantined"), load("audit_mapping")


def test_every_input_and_flag_accounted_for(corpus):
    _, report, eligible, held, audit = corpus
    cov = report["coverage"]
    assert cov["source_pages"] == cov["body_pages"] == 152
    assert cov["sections"] == 136 and cov["covered_units"] == cov["source_units"] == 5159
    assert cov["flags"] == cov["mapped_flags"] == len(audit) == 751
    assert len({f["flag_id"] for f in audit}) == 751
    assert sum("glyph_id" in f["stage1_flag"] for f in audit) == 686
    q = {c["chunk_id"]: c for c in held}
    for f in audit:
        assert f["direct_chunk_ids"]
        for cid in f["direct_chunk_ids"] + f["related_chunk_ids"]:
            assert f["flag_id"] in q[cid]["metadata"]["audit_flag_ids"]
    for c in eligible:
        m = c["metadata"]
        assert m["index_eligible"] and m["evidence_status"] == "unflagged"
        assert not m["issue_types"] and not m["audit_flag_ids"]
        assert not re.search("[■�\x00]", c["embedding_text"])
    assert report["totals"]["missing_metadata"] == {}


def test_each_chunk_matches_authoritative_source_and_budget(corpus, budget):
    _, _, eligible, held, _ = corpus
    inputs = {p.stem: json.loads(p.read_text(encoding="utf8")) for p in INPUT.glob("sample_*.json")}
    for r in eligible + held:
        m = r["metadata"]
        doc = inputs[Path(m["source_filename"]).stem]
        assert m["source_sha256"] == doc["source"]["sha256"]
        assert m["document_id"] == doc["metadata"]["document_code"]["text"]
        assert m["category"] == doc["metadata"]["classification"]["text"]
        assert 0 < m["token_count"] == budget.count(r["embedding_text"]) <= budget.limit
        assert r["embedding_text"].startswith(m["document_title"] + "\n" + m["section_heading"])
        assert m["page_start"] == min(u["page"] for u in r["source_evidence"])
        assert m["page_end"] == max(u["page"] for u in r["source_evidence"])
        for atom in r["source_evidence"]:
            assert atom["pointer"].startswith("/sections/")
            _, _, i, *_ = atom["pointer"].split("/")
            section = doc["sections"][int(i)]
            assert (section["number"], section["heading"]) == (
                m["section_number"],
                m["section_heading"],
            )
            obj = doc
            for key in atom["pointer"].split("/")[1:]:
                obj = obj[int(key)] if isinstance(obj, list) else obj[key]
            assert obj == atom["value"]


def test_corpus_faq_and_table_integrity(corpus):
    _, _, eligible, held, _ = corpus
    faqs, tables = {}, set()
    cross = set()
    for c in eligible + held:
        m = c["metadata"]
        if m["content_type"] == "faq":
            assert m["section_number"] == "23" and m["parts"] == 1
            key = (m["document_id"], m["faq_id"])
            assert key not in faqs
            faqs[key] = m
            assert len(c["source_evidence"]) == 6
        if m["content_type"] == "table":
            tables.add(m["table_id"])
            pages = {a["page"] for a in c["source_evidence"] if a["type"] == "row"}
            if len(pages) > 1:
                cross.add(m["table_id"])
    assert len(faqs) == 600 and len(tables) == 101 and len(cross) == 9
    assert sum(len(m["pages"]) > 1 for m in faqs.values()) == 81


def test_no_conflicting_policy_or_faq_duplicate_leaks(corpus):
    _, _, eligible, held, _ = corpus
    for c in eligible:
        assert not re.search(
            r"foreclos|part.prepay|membership year|stamp duty|full foreclosure|"
            r"annual fee waiver|auto.reversal",
            str([u["value"] for u in c["source_evidence"]]),
            re.I,
        )
    # The shared parent title is required provenance. An unrelated reporting
    # obligation under it must not inherit the foreclosure rate dispute.
    assert any(
        "foreclosure" in c["metadata"]["section_heading"].lower()
        and c["metadata"]["subsection_number"] == "6.3"
        for c in eligible
    )
    conflicts = Counter(reason for c in held for reason in c["metadata"]["issue_types"])
    assert conflicts["threshold_review"] and conflicts["waiver_period_conflict"]
    assert any(
        "related_foreclosure" in c["metadata"]["issue_types"]
        and not c["metadata"]["direct_flag_ids"]
        for c in held
    )


def test_byte_deterministic_rerun(corpus, budget, tmp_path):
    directory, report, eligible, held, _ = corpus
    assert len({c["chunk_id"] for c in eligible + held}) == len(eligible) + len(held)
    assert report == run(INPUT, tmp_path, budget)
    for original in directory.iterdir():
        assert original.read_bytes() == (tmp_path / original.name).read_bytes()


def test_divergent_answers_quarantine_the_matching_body_copy(budget):
    body = paragraph("The maximum is 50 per week.")
    faqs = [
        {
            "type": "faq",
            "page": 2,
            "id": f"Q{i:03}",
            "question": f"What is the maximum? (example case {i})",
            "answer": [paragraph(f"The maximum is {amount} per week.", 2)],
        }
        for i, amount in enumerate([50, 60], 1)
    ]
    for doc in (fixture([body], faqs), fixture(faqs, [body])):
        records, _, _ = build_document(doc, budget)
        assert len(records) == 3
        assert all(
            "divergent_faq_answers" in r["metadata"]["issue_types"]
            and not r["metadata"]["index_eligible"]
            for r in records
        )
