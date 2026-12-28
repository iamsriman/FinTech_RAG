"""Independent reference cells from MuPDF vector strokes and positioned characters."""

from collections import defaultdict
from itertools import pairwise, zip_longest

from .structure import policy_blocks


def source_cells(page):
    """Build rectangles from adjacent intersections without using Docling's grid.

    A single continuation row still has four sides, even if a table detector
    would reject it for not having a header and a body.
    """
    horizontal, vertical = [], []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] != "l":
                continue
            a, b = item[1:]
            if a.y == b.y:
                horizontal.append((a.y, min(a.x, b.x), max(a.x, b.x)))
            if a.x == b.x:
                vertical.append((a.x, min(a.y, b.y), max(a.y, b.y)))
    if not horizontal:
        return
    # Use the baseline and the middle of each printed character. A line may
    # contain multiple fonts and a long cell can have multiple baselines.
    glyphs = []
    for block in page.get_text("rawdict", flags=0)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                for char in span["chars"]:
                    value = char["c"]
                    if span["font"] == "ZapfDingbats" and value == "I":
                        value = "■"
                    x0, _, x1, _ = char["bbox"]
                    glyphs.append(((x0 + x1) / 2, char["origin"][1], value))

    for (top, left, right), (bottom, l2, r2) in pairwise(sorted(set(horizontal))):
        if (left, right) != (l2, r2):
            continue
        cuts = sorted(
            {x for x, start, end in vertical if start <= top < bottom <= end and left <= x <= right}
        )
        for x0, x1 in pairwise(cuts):
            lines = defaultdict(list)
            for x, y, char in glyphs:
                if x0 <= x < x1 and top <= y < bottom:
                    lines[round(y, 2)].append((x, char))
            text = " ".join("".join(c for _, c in sorted(lines[y])) for y in sorted(lines))
            yield (x0, top, x1, bottom), " ".join(text.split())


def compare_cells(page, reference, extracted):
    """Pair in physical order. Neither missing nor additional cells can pass."""
    checked, mismatches = 0, []
    for expected, actual in zip_longest(reference, extracted):
        if expected and actual:
            checked += 1
            boxes_agree = all(
                abs(a - b) < 0.05 for a, b in zip(expected[0], actual[0], strict=True)
            )
            if boxes_agree and expected[1] == actual[1]:
                continue
        mismatches.append({"page": page, "pdf_cell": expected, "parsed_cell": actual})
    return checked, mismatches


def check_tables(pdf, doc):
    parsed = defaultdict(list)
    for block in policy_blocks(doc):
        if block["type"] != "table":
            continue
        for page, (top, bottom), row in zip(
            block["row_pages"], block["row_bounds_pt"], block["rows"], strict=True
        ):
            for (left, right), value in zip(pairwise(block["columns_pt"]), row, strict=True):
                parsed[page].append(((left, top, right, bottom), value))

    checked, mismatches = 0, []
    for page in pdf:
        number = page.number + 1
        count, issues = compare_cells(number, source_cells(page), parsed.pop(number, []))
        checked += count
        mismatches.extend(issues)
    if parsed:
        raise ValueError("Table rows refer to nonexistent PDF pages")
    return checked, mismatches
