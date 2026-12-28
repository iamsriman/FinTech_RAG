"""Recover reading order for single-column text and rectangular ruled tables."""

import re
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass


def clean(text: str) -> str:
    text = " ".join(text.replace("\u200b", "").split())
    return re.sub(r"\*\*([^*]+)\*\*", r"\1", text)


@dataclass(frozen=True)
class Line:
    text: str
    left: float
    top: float
    bottom: float

    @classmethod
    def from_cell(cls, cell):
        rect = cell["rect"]
        return cls(cell["text"], rect["r_x0"], rect["r_y3"], rect["r_y0"])

    def inside(self, xs, ys):
        return ys[0] <= (self.top + self.bottom) / 2 < ys[-1] and xs[0] <= self.left < xs[-1]

    def margin(self, height):
        # Never use frequency alone: the same policy text can occur many times.
        if self.bottom < height * 0.05 or self.top > height * 0.95:
            text = re.sub(r"^Page \d+( of \d+)?$", "Page", self.text.strip(), flags=re.I)
            return (round(self.top), text)
        return None


def grids(lines):
    """Return grid boundaries in points from Docling's top-left page origin."""
    verticals = defaultdict(set)
    horizontals = defaultdict(set)
    for line in lines:
        x, y, right, bottom = (round(line[k], 2) for k in ("l", "t", "r", "b"))
        if x == right:
            verticals[y, bottom].add(x)
        elif y == bottom:
            horizontals[x, right].add(y)
    for (top, bottom), edges in sorted(verticals.items()):
        xs = sorted(edges)
        ys = sorted(y for y in horizontals[xs[0], xs[-1]] if top <= y <= bottom)
        if len(xs) >= 3 and len(ys) >= 2 and ys[0] == top and ys[-1] == bottom:
            yield xs, ys


def page_items(page, lines, warnings):
    number = page["page"]
    items = []
    # Word cells are in PDF painting order, including wrapped text within a cell.
    words = [Line.from_cell(w) for w in page["words"]]
    for xs, ys in grids(page["lines"]):
        cells = [[""] * (len(xs) - 1) for _ in ys[1:]]
        lines = [line for line in lines if not line.inside(xs, ys)]
        for word in words:
            if not word.inside(xs, ys):
                continue
            row = bisect_right(ys, (word.top + word.bottom) / 2) - 1
            col = bisect_right(xs, word.left) - 1
            cells[row][col] = clean(cells[row][col] + " " + word.text)
        if any(not cell for row in cells for cell in row):
            warnings.append(f"Page {number} has empty table cells. Check the grid.")
        items.append(
            (
                ys[0],
                {
                    "type": "table",
                    "page": number,
                    "rows": cells,
                    "row_pages": [number] * len(cells),
                    "columns_pt": xs,
                    "row_bounds_pt": list(zip(ys, ys[1:])),
                },
            )
        )

    previous = None
    for line in lines:
        # In this template wrapped lines are closer than separate paragraphs.
        wraps = (
            previous
            and abs(line.left - previous.left) < 2
            and 0 <= line.top - previous.bottom < 5.5
            and not line.text.startswith(("•", "\x7f"))
        )
        if wraps:
            items[-1][1]["text"] += " " + line.text
        else:
            items.append((line.top, {"type": "paragraph", "page": number, "text": line.text}))
        previous = line
    for _, block in sorted(items, key=lambda pair: pair[0]):
        if "text" in block:
            text = clean(block["text"])
            if text.startswith(("•", "\x7f")):
                block["type"] = "list_item"
                text = text[1:].strip()
            elif re.match(r"^\d+[.)]\s+", text):
                block["type"] = "list_item"
                block["ordered"] = True
            block["text"] = text
        yield block


def ordered_blocks(pages, warnings):
    by_page = []
    margins = Counter()
    for page in pages:
        lines = [Line.from_cell(c) for c in page["cells"] if c["text"].strip()]
        if not lines:
            raise ValueError(f"Page {page['page']} has no native text. Check for scans.")
        height = page["size"]["height"]
        margins.update({line.margin(height) for line in lines} - {None})
        by_page.append(sorted(lines, key=lambda line: (line.top, line.left)))

    blocks, removed = [], []
    for page, lines in zip(pages, by_page, strict=True):
        kept = []
        for line in lines:
            if margins[line.margin(page["size"]["height"])] >= 2:
                removed.append({"page": page["page"], "text": line.text})
            else:
                kept.append(line)
        for item in page_items(page, kept, warnings):
            last = blocks[-1] if blocks else None
            if (
                item["type"] == "table"
                and last
                and last["type"] == "table"
                and last["row_pages"][-1] + 1 == item["page"]
                and last["columns_pt"] == item["columns_pt"]
                and last["rows"][0] != item["rows"][0]
            ):
                last["rows"].extend(item["rows"])
                last["row_pages"].extend(item["row_pages"])
                last["row_bounds_pt"].extend(item["row_bounds_pt"])
            else:
                blocks.append(item)
    return blocks, removed
