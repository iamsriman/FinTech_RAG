"""Keep uncertainty at the affected character span or table cell."""

import re
from collections import Counter, defaultdict

import pymupdf
from PIL import Image

from .structure import policy_blocks

MARKER = re.compile(r"[■�\x00]")
AMOUNT = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?[LK]?")
GROUPED = re.compile(r"\d{1,3}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+")
CLASSES = ("confirmed_currency", "bullet", "other_symbol", "unresolved")


def text_fields(doc):
    """Yield the local owner, physical page, field coordinates and its text."""
    for block in policy_blocks(doc):
        if block["type"] == "table":
            for r, (page, row) in enumerate(zip(block["row_pages"], block["rows"], strict=True)):
                for c, value in enumerate(row):
                    yield block, page, {"field": "rows", "row": r, "column": c}, value
        else:
            field = "question" if block["type"] == "faq" else "text"
            yield block, block["page"], {"field": field}, block[field]


def render_shape(page, box):
    pix = page.get_pixmap(matrix=pymupdf.Matrix(8, 8), clip=box, colorspace=pymupdf.csGRAY)
    mask = Image.frombytes("L", (pix.width, pix.height), pix.samples).point(
        lambda gray: 255 if gray < 130 else 0
    )
    ink = mask.getbbox()
    if not ink:
        return "blank"
    x0, y0, x1, y1 = ink
    width, height = x1 - x0, y1 - y0
    if abs(width - height) <= 2 and mask.histogram()[255] >= 0.98 * width * height:
        return "solid_square"
    return "other"


def square_traces(page):
    """Check the actual ReportLab text operators, font resource and rendered ink."""
    fonts = [f for f in page.get_fonts() if f[3] == "ZapfDingbats"]
    if len(fonts) != 1:
        return []
    xref, _, subtype, name, resource, encoding = fonts[0][:6]
    font = page.parent.xref_object(xref)
    stream = page.read_contents()
    draws = re.findall(
        rb"/" + re.escape(resource.encode()) + rb"\s+[\d.]+\s+Tf\s+[\d.]+\s+TL\s+\(n\)\s+Tj", stream
    )
    traces = [
        char for span in page.get_texttrace() if span["font"] == name for char in span["chars"]
    ]
    standard = (
        len(draws) == len(traces)
        and subtype == "Type1"
        and not encoding
        and "/ToUnicode" not in font
        and "/Encoding" not in font
    )
    return [
        {
            "font": name,
            "resource": resource,
            "font_xref": xref,
            "source_byte": 110 if standard else None,
            "glyph_id": gid,
            "bbox_pt": [round(v, 3) for v in box],
            "render": render_shape(page, box),
        }
        for _, gid, _, box in traces
    ]


def mark_span(text, start):
    match = AMOUNT.match(text, start + 1)
    reasons = ["unresolved_glyph"]
    if not match:
        return start + 1, reasons
    reasons.append("unverified_unit")
    integer = match[0].split(".")[0].rstrip("LK")
    if "," in integer and not GROUPED.fullmatch(integer):
        reasons.append("irregular_digit_grouping")
    return match.end(), reasons


def audit_glyphs(pdf, doc, text_mismatch_pages):
    by_page = defaultdict(list)
    for block, page, location, text in text_fields(doc):
        for marker in MARKER.finditer(text):
            by_page[page].append((block, location, text, marker.start()))

    records = []
    for number, fields in sorted(by_page.items()):
        traces = square_traces(pdf[number - 1])
        # Only join by occurrence order when independently decoded page text agrees.
        aligned = len(traces) == len(fields) and number not in text_mismatch_pages
        if not aligned:
            doc["warnings"].append(f"Unverified glyph positions on page {number}.")
        for i, (block, location, text, start) in enumerate(fields):
            end, reasons = mark_span(text, start)
            flag = {
                **location,
                "start": start,
                "end": end,
                "reasons": reasons,
                "glyph_id": len(records) + 1,
                "review_required": True,
            }
            block.setdefault("evidence_flags", []).append(flag)
            trace = traces[i] if aligned else None
            if trace and trace.get("source_byte") == 110 and trace["render"] == "solid_square":
                basis = "Printed square with no recoverable underlying character"
            else:
                basis = "Insufficient source evidence for a replacement"
            records.append(
                {
                    **flag,
                    "document": doc["source"]["filename"],
                    "page": number,
                    "context": text,
                    "original": text[start:end],
                    "replacement": None,
                    "classification": "unresolved",
                    "decision_basis": basis,
                    "pdf": trace,
                }
            )

    counts = Counter(r["classification"] for r in records)
    irregular = sum("irregular_digit_grouping" in r["reasons"] for r in records)
    if irregular:
        doc["warnings"].append(f"Irregular digit grouping in {irregular} printed amount(s).")
    return {
        "glyphs": records,
        "glyph_status": {key: counts[key] for key in CLASSES},
        "irregular_amounts": irregular,
        "rendered_squares": sum((r["pdf"] or {}).get("render") == "solid_square" for r in records),
    }


def apply_review(doc, reviews):
    """Replay local visual findings only on the exact source that was reviewed."""
    notes = reviews.get(doc["source"]["sha256"], [])
    findings = Counter()
    details = {}
    fields = list(text_fields(doc))
    for note in notes:
        phrase, reason = note["phrase"], note["reason"]
        hits = [
            (block, location, text.index(phrase))
            for block, _, location, text in fields
            if phrase in text
        ]
        if not phrase or len(hits) != note["expected"]:
            raise ValueError(f"Review anchors changed for {reason}. Recheck the PDF.")
        for block, location, begin in hits:
            block.setdefault("evidence_flags", []).append(
                {
                    **location,
                    "start": begin,
                    "end": begin + len(phrase),
                    "review_required": True,
                    "reasons": [reason],
                }
            )
        findings[reason] += len(hits)
        details[reason] = note["detail"]
    for reason, count in findings.items():
        doc["warnings"].append(f"{reason} ({count} spans). {details[reason]}")
    doc["checks"]["review_findings"] = dict(findings)
