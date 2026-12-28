"""Independent, page-by-page coverage check. PyMuPDF never supplies policy text."""

import re
from collections import defaultdict

import pymupdf

from .evidence import audit_glyphs
from .headings import heading_audit
from .verify_tables import check_tables
from .structure import policy_blocks, walk


def policy_text(blocks):
    for block in walk(blocks):
        if block["type"] == "table":
            for page, row in zip(block["row_pages"], block["rows"], strict=True):
                yield page, " ".join(row)
        elif block["type"] == "faq":
            yield block["page"], f"{block['id']}: {block['question']}"
        else:
            yield block["page"], block["text"]


def page_text(doc):
    parts = defaultdict(list)
    for field in doc["metadata"].values():
        prefix = field["label"] + ": " if "label" in field else ""
        parts[field["page"]].append(prefix + field["text"])
    for block in doc["table_of_contents"]:
        parts[block["page"]].append(block["text"])
    for page, text in policy_text(doc["preamble"]):
        parts[page].append(text)
    for section in doc["sections"]:
        parts[section["page"]].append(section["heading"])
        for page, text in policy_text(section["blocks"]):
            parts[page].append(text)
    return {page: " ".join(texts) for page, texts in parts.items()}


def compact(text):
    return re.sub(r"\s+|[•\x7f]|\*\*|\u200b", "", text)


def original_text(page):
    parts = []
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                # MuPDF decodes the square as I (73). The PDF byte is checked separately.
                text = span["text"]
                if span["font"] == "ZapfDingbats":
                    text = text.replace("I", "■")
                parts.append(text)
    return " ".join(parts)


def audit(path, doc):
    warnings = doc["warnings"]
    extracted = page_text(doc)
    unknown = {
        page: len(re.findall(r"[■�\x00]", text))
        for page, text in extracted.items()
        if re.search(r"[■�\x00]", text)
    }
    if unknown:
        warnings.append(
            f"{sum(unknown.values())} unresolved glyphs on {len(unknown)} pages. "
            "Verify units against an authoritative source. No substitution made."
        )
    unmatched = []
    with pymupdf.open(path) as pdf:
        doc["pdf_metadata"] = pdf.metadata
        if len(pdf) != doc["page_count"]:
            raise ValueError("Independent page counts disagree")
        checked, mismatches = check_tables(pdf, doc)
        for page in pdf:
            number = page.number + 1
            original = compact(original_text(page))
            for removed in doc["removed_margins"]:
                if removed["page"] == number:
                    original = original.replace(compact(removed["text"]), "", 1)
            if compact(extracted.get(number, "")) != original:
                unmatched.append(number)
        headings = heading_audit(pdf, doc)
        evidence = audit_glyphs(pdf, doc, unmatched)
    if unmatched:
        warnings.append(
            f"Text or reading order differs from independent extraction on pages {unmatched}."
        )
    if mismatches:
        warnings.append(f"Check {len(mismatches)} table cells at the coordinates listed in checks.")
    faqs = [b for b in policy_blocks(doc) if b["type"] == "faq"]
    for faq in faqs:
        if not faq["answer"] or faq["answer"][0]["type"] == "list_item":
            warnings.append(f"Check answer to {faq['id']} on page {faq['page']}.")
    if len({f["id"] for f in faqs}) != len(faqs):
        warnings.append("Duplicate FAQ identifiers. Entries retained in order.")
    doc["checks"] = {
        **evidence,
        "heading_audit": headings,
        "table_check_method": "MuPDF vector stroke intersections and positioned characters",
        "unresolved_glyphs_by_page": unknown,
        "text_mismatch_pages": unmatched,
        "table_cells_checked": checked,
        "table_cell_mismatches": mismatches,
        "matching_pages": doc["page_count"] - len(unmatched),
    }
