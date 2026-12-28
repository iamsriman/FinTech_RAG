"""Synthetic fixtures stay in Git. Source-specific checks use local PDFs only."""

import hashlib
import json
import re
import sys

import pymupdf
import pytest

from ingestion.audit import audit, compact, original_text, page_text, policy_text
from ingestion.evidence import apply_review, audit_glyphs
from ingestion.headings import heading_audit
from ingestion.verify_tables import check_tables
from ingestion.export import markdown, summary
from ingestion.layout import clean, ordered_blocks
from ingestion.structure import policy_blocks, structure
from scripts import parse_documents as cli


def cell(text, y, x=50):
    return {"text": text, "rect": {"r_x0": x, "r_y3": y, "r_y0": y + 8}}


def page(n, *cells):
    return {"page": n, "size": {"height": 800}, "cells": list(cells), "lines": [], "words": []}


def raw(*pages):
    return {
        "source": "example.pdf",
        "sha256": "test",
        "docling": "test",
        "docling_parse": "test",
        "pages": pages,
    }


def test_conservative_cleanup():
    assert clean("  **4.00%**\n p.a.  unless\t≤ ■2,000.50  ") == "4.00% p.a. unless ≤ ■2,000.50"
    assert (
        clean("**NOT** free if overdue.  * Conditions apply.")
        == "NOT free if overdue. * Conditions apply."
    )


def test_repeating_margins_keep_repeated_policy():
    pages = [
        page(i, cell("Header", 10), cell("Never waive this fee.", 100), cell(f"Page {i} of 2", 770))
        for i in (1, 2)
    ]
    blocks, removed = ordered_blocks(pages, [])
    assert len(removed) == 4
    assert [b["text"] for b in blocks] == ["Never waive this fee."] * 2


def test_front_matter_and_printed_numbers():
    doc = structure(
        raw(
            page(
                1,
                cell("Test policy", 50),
                cell("Document Code: A-7", 80),
                cell("Table of Contents", 110),
                cell("• [Section 1: Old](#one)", 140),
                cell("Section 2: Actual", 200),
                cell("2.4 Other", 240),
                cell("• Rule 2.4.1: Pay", 260),
                cell("only on demand.", 271),
                cell("Section 2.8: Fees", 300),
                cell("1. Review", 320),
            )
        )
    )
    assert doc["metadata"]["document_code"]["text"] == "A-7"
    assert doc["table_of_contents"][1]["number"] == "1"
    assert [s["number"] for s in doc["sections"]] == ["2"]
    sub, rule, fees, ordered = list(policy_blocks(doc))
    assert sub["type"] == fees["type"] == "subheading"
    assert fees["subsection_number"] == "2.8"
    assert rule["subsection_number"] == "2.4.1"
    assert rule["text"] == "Rule 2.4.1: Pay only on demand."
    assert ordered["ordered"]
    assert any("Contents only" in w for w in doc["warnings"])


def test_faq_across_pages_and_annex():
    doc = structure(
        raw(
            page(1, cell("Section 8: FAQs", 60), cell("Q007: When?", 100)),
            page(
                2,
                cell("After approval.", 60),
                cell("• Exception", 80),
                cell("Q009: Why?", 100),
                cell("For review.", 130),
                cell("Section A-01: Annex", 180),
                cell("Separate.", 200),
            ),
        )
    )
    first, last = doc["sections"][0]["blocks"]
    assert first["id"] == "Q007" and first["page"] == 1
    assert [a["page"] for a in first["answer"]] == [2, 2]
    assert last["id"] == "Q009" and len(last["answer"]) == 1
    assert doc["sections"][1]["number"] == "A-01"
    assert "For review." in markdown(doc)


def test_grid_recovers_merged_text_and_continuation():
    pages = []
    for n, (a, b) in enumerate([("Type", "Rate"), ("X", "3.25%")], 1):
        y = 700 if n == 1 else 50
        p = page(n, cell(a + " " + b, y + 4))
        p["words"] = [cell(a, y + 4), cell(b, y + 4, 145)]
        p["lines"] = [{"l": x, "r": x, "t": y, "b": y + 20} for x in (40, 140, 240)]
        p["lines"] += [{"l": 40, "r": 240, "t": t, "b": t} for t in (y, y + 20)]
        pages.append(p)
    blocks, _ = ordered_blocks(pages, [])
    assert len(blocks) == 1
    assert blocks[0]["rows"] == [["Type", "Rate"], ["X", "3.25%"]]
    assert blocks[0]["row_pages"] == [1, 2]


def test_no_native_text_fails():
    with pytest.raises(ValueError, match="no native text"):
        structure(raw(page(1)))


def test_limit_and_failure_report(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    source = tmp_path / "data/raw"
    source.mkdir(parents=True)
    for i in reversed(range(6)):
        (source / f"{i}.pdf").touch()

    def fail(path, output, raw_dir):
        raise ValueError("Bad input")

    monkeypatch.setattr(cli, "parse_one", fail)
    monkeypatch.setattr(sys, "argv", ["parse_documents.py", "--limit", "1"])
    assert cli.main() == 1
    report = json.loads((tmp_path / "data/processed/parsing_report.limit.json").read_text())
    assert report["totals"]["failures"] == 1
    assert report["failures"][0]["file"] == "0.pdf"
    monkeypatch.setattr(sys, "argv", ["parse_documents.py", "--limit", "0"])
    with pytest.raises(SystemExit, match="2"):
        cli.main()


def test_missing_documents_stop_before_conversion(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["parse_documents.py"])
    with pytest.raises(SystemExit, match="2"):
        cli.main()
    assert not (tmp_path / "data/processed").exists()


def test_representative_pdf(tmp_path):
    path = cli.ROOT / "data/raw/sample_1.pdf"
    if not path.is_file():
        pytest.skip("Local pilot PDF absent")
    assert cli.run([path], tmp_path, tmp_path / "raw", limited=True) == 0
    doc = json.loads((tmp_path / f"{path.stem}.json").read_text(encoding="utf-8"))
    assert (tmp_path / f"{path.stem}.md").is_file()
    assert (tmp_path / "raw" / f"{path.stem}.docling.json").is_file()
    blocks = list(policy_blocks(doc))
    table = next(b for b in blocks if b["type"] == "table")
    faq = next(b for b in blocks if b["type"] == "faq" and b["id"] == "Q022")
    with pymupdf.open(path) as pdf:
        assert table["rows"] == pdf[0].find_tables().tables[0].extract()
        section = doc["sections"][1]
        text = compact(original_text(pdf[section["page"] - 1]))
        assert compact(section["heading"] + "".join(b["text"] for b in section["blocks"])) in text
        pair = faq["question"] + faq["answer"][0]["text"]
        assert compact(pair) in compact(original_text(pdf[faq["page"] - 1]))
        assert len(page_text(doc)) == len(pdf) == doc["checks"]["matching_pages"]
    assert summary(doc)["faqs"] == 100
    assert not doc["checks"]["table_cell_mismatches"]


@pytest.mark.parametrize("index", range(1, 7))
def test_corpus_from_raw_extractions(index):
    source = cli.ROOT / f"data/raw/sample_{index}.pdf"
    saved = cli.ROOT / f"storage/extractions/{source.stem}.docling.json"
    if not source.is_file() or not saved.is_file():
        pytest.skip("Run the full batch to enable local corpus checks")
    doc = structure(json.loads(saved.read_text(encoding="utf-8")))
    assert doc["source"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    audit(source, doc)
    assert not doc["checks"]["text_mismatch_pages"]
    glyphs = doc["checks"]["glyphs"]
    assert len(glyphs) == sum(doc["checks"]["unresolved_glyphs_by_page"].values())
    assert all(
        g["pdf"]["render"] == "solid_square"
        and g["pdf"]["source_byte"] == 110
        and g["replacement"] is None
        for g in glyphs
    )
    assert all(h["status"] != "extraction_disagreement" for h in doc["checks"]["heading_audit"])
    assert not doc["checks"]["table_cell_mismatches"]
    assert all(
        doc["metadata"][key]["text"]
        for key in (
            "title",
            "document_code",
            "effective_date",
            "classification",
            "issuing_authority",
        )
    )
    assert doc["table_of_contents"] and not doc["preamble"]
    faqs = [b for b in policy_blocks(doc) if b["type"] == "faq"]
    with pymupdf.open(source) as pdf:
        pages = [original_text(page) for page in pdf]
        starts = [
            (p, label)
            for p, text in enumerate(pages, 1)
            for label in re.findall(r"\b(Q\d{3}):", text)
        ]
        assert starts == [(b["page"], b["id"]) for b in faqs]
        # Compare each complete PDF interval, including notes before the next
        # question. Stop the final answer at a printed annex, if present.
        intervals = re.split(r"(?=\bQ\d{3}:)", " ".join(pages))[1:]
        intervals[-1] = re.split(r"Section [A-Z]+-EXT-\d+:", intervals[-1])[0]
        for faq, interval in zip(faqs, intervals, strict=True):
            assert compact(" ".join(t for _, t in policy_text([faq]))) == compact(interval)
    for b in policy_blocks(doc):
        if b["type"] != "table":
            continue
        for flag in b.get("evidence_flags", []):
            r, c = flag["row"], flag["column"]
            g = glyphs[flag["glyph_id"] - 1]
            assert g["page"] == b["row_pages"][r]
            x0, y0, x1, y1 = g["pdf"]["bbox_pt"]
            assert b["columns_pt"][c] <= x0 < x1 <= b["columns_pt"][c + 1]
            assert b["row_bounds_pt"][r][0] <= y0 < y1 <= b["row_bounds_pt"][r][1]
    assert [q["id"] for q in faqs] == [f"Q{i:03}" for i in range(1, 101)]
    assert all(
        [b["type"] for b in faq["answer"]] == ["paragraph"] + 4 * ["list_item"] for faq in faqs
    )
    assert all(
        cell
        for b in policy_blocks(doc)
        if b["type"] == "table"
        for row in b["rows"]
        for cell in row
    )


def test_evidence_is_local_to_the_uncertain_cell(monkeypatch):
    table = {
        "type": "table",
        "rows": [["Rate", "Limit"], ["3.10%", "■5,00,0"]],
        "row_pages": [1, 2],
        "page": 1,
    }
    doc = {
        "source": {"filename": "synthetic.pdf"},
        "preamble": [table],
        "sections": [],
        "warnings": [],
    }
    monkeypatch.setattr(
        "ingestion.evidence.square_traces",
        lambda page: [{"render": "solid_square", "bbox_pt": [10, 20, 30, 40]}],
    )
    result = audit_glyphs([None, None], doc, [])
    assert result["glyph_status"]["unresolved"] == 1
    assert result["irregular_amounts"] == 1
    (record,) = result["glyphs"]
    assert record["page"] == 2 and record["replacement"] is None
    (flag,) = table["evidence_flags"]
    assert (flag["row"], flag["column"]) == (1, 1)
    assert table["rows"][1] == ["3.10%", "■5,00,0"]


def test_question_offsets_and_unaligned_glyphs(monkeypatch):
    doc = structure(
        raw(
            page(
                1,
                cell("Section 8: FAQ", 60),
                cell("Q1: ■12,345 or ■1,00,000?", 90),
                cell("Check both.", 120),
            )
        )
    )
    monkeypatch.setattr("ingestion.evidence.square_traces", lambda page: [])
    result = audit_glyphs([None], doc, [])
    faq = doc["sections"][0]["blocks"][0]
    assert [faq["question"][f["start"] : f["end"]] for f in faq["evidence_flags"]] == [
        "■12,345",
        "■1,00,000",
    ]
    assert result["irregular_amounts"] == 0
    assert all(g["pdf"] is None for g in result["glyphs"])
    assert "evidence_flags" not in faq["answer"][0]


def test_independent_grid_detects_wrong_columns_and_omissions():
    table = {
        "type": "table",
        "rows": [["Fee", "Tax"], ["10", "2"]],
        "columns_pt": [20, 110, 200],
        "row_bounds_pt": [[30, 60], [60, 90]],
        "row_pages": [1, 1],
    }
    doc = {"preamble": [table], "sections": []}
    with pymupdf.open() as pdf:
        p = pdf.new_page()
        for y in (30, 60, 90):
            p.draw_line((20, y), (200, y))
        for x in (20, 110, 200):
            p.draw_line((x, 30), (x, 90))
        for x, y, t in [(25, 50, "Fee"), (115, 50, "Tax"), (25, 80, "10"), (115, 80, "2")]:
            p.insert_text((x, y), t)
        assert check_tables(pdf, doc) == (4, [])
        table["columns_pt"][1] = 105
        assert len(check_tables(pdf, doc)[1]) == 4
        table["columns_pt"][1] = 110
        table["rows"][1].reverse()
        assert len(check_tables(pdf, doc)[1]) == 2
        doc["preamble"].clear()
        assert len(check_tables(pdf, doc)[1]) == 4


def test_printed_gaps_are_distinct_from_parser_loss():
    doc = structure(
        raw(
            page(
                1,
                cell("Table of Contents", 60),
                cell("• [Section 1: Title](#one)", 90),
                cell("• [Section 2: Fees](#two)", 120),
            ),
            page(2, cell("Section 1: New title", 60)),
        )
    )
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((30, 60), "[Section 1: Title](#one)\n[Section 2: Fees](#two)")
        pdf.new_page().insert_text((30, 60), "Section 1: New title")
        first, second = heading_audit(pdf, doc)
        assert first["status"] == "source_title_difference" and first["body_page"] == 2
        assert second["status"] == "source_toc_only" and second["body_page"] is None
        doc["sections"].clear()
        assert heading_audit(pdf, doc)[0]["status"] == "extraction_disagreement"


def test_review_replay_checks_source_and_anchor():
    doc = structure(raw(page(1, cell("Section 2: Fees", 60), cell("Before renewal.", 90))))
    doc["checks"] = {}
    note = {"phrase": "renewal", "reason": "period", "expected": 1, "detail": "Verify term."}
    apply_review(doc, {"other": [note]})
    block = doc["sections"][0]["blocks"][0]
    assert "evidence_flags" not in block
    apply_review(doc, {"test": [note]})
    (flag,) = block["evidence_flags"]
    assert block["text"][flag["start"] : flag["end"]] == "renewal"
    with pytest.raises(ValueError, match="anchors"):
        apply_review(doc, {"test": [dict(note, expected=2)]})


def test_existing_raw_is_never_overwritten(tmp_path):
    pdf = tmp_path / "synthetic.pdf"
    pdf.write_bytes(b"changed")
    saved = tmp_path / "synthetic.docling.json"
    original = b'{"source":"synthetic.pdf","sha256":"stale"}'
    saved.write_bytes(original)
    with pytest.raises(ValueError, match="differs"):
        cli.parse_one(pdf, tmp_path, tmp_path)
    assert saved.read_bytes() == original
