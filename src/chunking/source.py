"""Lossless references into Stage 1 schema v2. Pointers are relative to a document."""

import hashlib
import json
from dataclasses import dataclass, field


def stable_id(kind, *parts):
    key = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return kind + "_" + hashlib.sha256(key.encode()).hexdigest()[:24]


@dataclass
class Unit:
    path: str
    page: int | None
    kind: str
    value: str | list[str]
    direct: set = field(default_factory=set)
    related: set = field(default_factory=set)
    issues: set = field(default_factory=set)

    def text(self):
        if self.kind == "row":
            return " | ".join(self.value)
        return ("- " if self.kind == "list_item" else "") + self.value

    def original(self):
        return {"pointer": self.path, "page": self.page, "type": self.kind, "value": self.value}


@dataclass
class Group:
    section: dict
    kind: str
    path: str
    units: list[Unit]
    context: list[Unit] = field(default_factory=list)
    after: list[Unit] = field(default_factory=list)
    subsection: str | None = None
    faq_id: str | None = None

    def all_units(self):
        return self.context + self.units + self.after


def read_document(doc):
    """Keep a header, subheading or question as shared context when parts are necessary."""
    if doc.get("schema_version") != 2 or doc.get("preamble"):
        raise ValueError("Expected Stage 1 v2 with a fully sectioned body")
    checks = doc["checks"]
    if checks["text_mismatch_pages"] or checks["table_cell_mismatches"]:
        raise ValueError("Resolve Stage 1 extraction disagreements before chunking")
    verified = {
        (h["number"], h["body_heading"], h["body_page"])
        for h in checks["heading_audit"]
        if h["body_page"] is not None
        and h["status"] in {"source_title_difference", "match", "source_body_only"}
    }
    flags, groups = {}, []
    glyphs = {g["glyph_id"]: g for g in checks["glyphs"]}
    seen_glyphs = set()

    def unit(block, path, key="text", row=None):
        value = block[key]
        page = block.get("page")
        suffix = "/" + key
        kind = block["type"]
        if row is not None:
            value, page = value[row], block["row_pages"][row]
            kind, suffix = "row", f"/rows/{row}"
        elif key == "question":
            kind = "question"
        u = Unit(path + suffix, page, kind, value)
        if type(page) is not int or not 1 <= page <= doc["page_count"]:
            u.issues.add("unknown_page")
        if not value:
            u.issues.add("empty_evidence")
        for i, flag in enumerate(block.get("evidence_flags", [])):
            if flag["field"] != key:
                raise ValueError(f"Flag has incorrect field at {path}")
            if row is not None and flag["row"] != row:
                continue
            column = flag.get("column")
            if row is not None and not 0 <= column < len(value):
                raise ValueError(f"Invalid column at {path}")
            text = value if row is None else value[column]
            start, end = flag["start"], flag["end"]
            if not 0 <= start < end <= len(text) or not flag["reasons"]:
                raise ValueError(f"Invalid evidence span at {path}")
            if "glyph_id" in flag:
                g = glyphs[flag["glyph_id"]]
                if (
                    g["context"] != text
                    or g["original"] != text[start:end]
                    or g["page"] != page
                    or any(g[k] != v for k, v in flag.items())
                    or flag["glyph_id"] in seen_glyphs
                ):
                    raise ValueError(f"Glyph audit disagreement at {path}")
                seen_glyphs.add(flag["glyph_id"])
            pointer = f"{path}/evidence_flags/{i}"
            fid = stable_id("flag", doc["source"]["sha256"], pointer, flag)
            flags[fid] = {
                "flag_id": fid,
                "source_filename": doc["source"]["filename"],
                "source_sha256": doc["source"]["sha256"],
                "page": page,
                "flag_pointer": pointer,
                "evidence_pointer": u.path,
                "span": text[start:end],
                "stage1_flag": flag,
                "direct_chunk_ids": [],
                "related_chunk_ids": [],
            }
            u.direct.add(fid)
            u.issues.update(flag["reasons"])
        return u

    for index, section in enumerate(doc["sections"]):
        if (section["number"], section["heading"], section["page"]) not in verified:
            raise ValueError(f"Unverified body heading: {section['heading']}")
        base = f"/sections/{index}/blocks"
        blocks = section["blocks"]
        sub, heading, pending = None, [], []

        def flush():
            if pending:
                groups.append(Group(section, "text", base, pending.copy(), heading, subsection=sub))
                pending.clear()

        i = 0
        while i < len(blocks):
            path = f"{base}/{i}"
            b = blocks[i]
            kind = b["type"]
            if kind in ("paragraph", "list_item"):
                pending.append(unit(b, path))
            elif kind == "subheading":
                flush()
                sub, heading = b.get("subsection_number"), [unit(b, path)]
            elif kind == "faq":
                flush()
                question = unit(b, path, "question")
                answers = [unit(a, f"{path}/answer/{j}") for j, a in enumerate(b["answer"])]
                if not answers or not b.get("id"):
                    question.issues.add("incomplete_faq")
                groups.append(
                    Group(section, "faq", path, answers, heading + [question], [], sub, b.get("id"))
                )
            elif kind == "table":
                # Preserve the immediate lead-in and inline notes with every row group.
                intro = [pending.pop()] if pending and pending[-1].value.endswith(":") else []
                flush()
                rows = [unit(b, path, "rows", j) for j in range(len(b["rows"]))]
                if (
                    len(rows) < 2
                    or len(rows) != len(b["row_pages"])
                    or any(len(r.value) != len(rows[0].value) for r in rows)
                ):
                    raise ValueError(f"Invalid grid at {path}")
                notes = []
                while i + 1 < len(blocks) and blocks[i + 1]["type"] in {
                    "paragraph",
                    "list_item",
                    "footnote",
                }:
                    following = blocks[i + 1]
                    if (
                        not intro
                        and not following["text"]
                        .lower()
                        .startswith(("note:", "footnote:", "*", "except ", "subject to "))
                        and following["type"] != "footnote"
                    ):
                        break
                    i += 1
                    notes.append(unit(following, f"{base}/{i}"))
                groups.append(
                    Group(section, "table", path, rows[1:], heading + intro + rows[:1], notes, sub)
                )
            else:
                raise ValueError(f"Unsupported Stage 1 block {kind}")
            i += 1
        flush()
    if seen_glyphs != set(glyphs):
        raise ValueError("Unmapped glyph records")
    return groups, flags
