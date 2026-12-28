"""Interpret printed labels only. The contents list does not establish body headings."""

import re

from .layout import ordered_blocks

SECTION = re.compile(r"^(?:Section|Subsection)\s+([\w.-]+)\s*:\s*(.+)", re.I)
QUESTION = re.compile(r"^(Q\d+|Question\s+\d+|Q)\s*:\s*(.+)", re.I)
SUBNUMBER = re.compile(r"^(?:[A-Za-z -]+ )?(\d+(?:\.\d+)+)\s*[:)]")
SUBHEADING = re.compile(r"^(?:(?:Section|Subsection) )?(\d+(?:\.\d+)+):?\s+\S", re.I)
FIELD = re.compile(
    r"^(Document Code|Effective Date|Issuing Authority|Classification):\s*(.*)", re.I
)


def front_matter(blocks, warnings):
    meta, toc = {}, []
    index = 0
    if len(blocks) > 1 and FIELD.match(blocks[1].get("text", "")):
        meta["title"] = blocks[0]
        index = 1
    else:
        warnings.append("Title not identified. Inspect the first page.")
    while index < len(blocks):
        block = blocks[index]
        match = FIELD.match(block.get("text", ""))
        if not match:
            break
        name = match[1].lower().replace(" ", "_")
        meta[name] = {"text": match[2], "page": block["page"], "label": match[1]}
        index += 1
    if index < len(blocks) and blocks[index].get("text", "").lower() == "table of contents":
        toc.append(blocks[index])
        index += 1
        while index < len(blocks):
            entry = blocks[index]
            match = SECTION.match(entry.get("text", "").lstrip("["))
            if not match or entry["type"] != "list_item":
                break
            toc.append({**entry, "number": match[1]})
            index += 1
    if len(toc) < 2:
        warnings.append("No structured table of contents identified.")
    return meta, toc, blocks[index:]


def structure(raw):
    warnings = []
    blocks, removed = ordered_blocks(raw["pages"], warnings)
    metadata, toc, body = front_matter(blocks, warnings)
    sections = []
    preamble = []
    current = preamble
    faq = None
    for block in body:
        text = block.get("text", "")
        if block["type"] == "paragraph" and (sub := SUBHEADING.match(text)):
            current.append({**block, "type": "subheading", "subsection_number": sub[1]})
            faq = None
        elif heading := SECTION.match(text):
            section = {"number": heading[1], "heading": text, "page": block["page"], "blocks": []}
            sections.append(section)
            current = section["blocks"]
            faq = None
        elif question := QUESTION.match(text):
            faq = {
                "type": "faq",
                "id": question[1],
                "question": question[2],
                "page": block["page"],
                "answer": [],
            }
            current.append(faq)
        else:
            if number := SUBNUMBER.match(text):
                block["subsection_number"] = number[1]
            (faq["answer"] if faq else current).append(block)

    if not sections:
        warnings.append("No section labels recognized. Inspect preamble.")
    headings = {s["number"]: s["heading"] for s in sections}
    listed = {entry["number"]: entry["text"].split("]")[0].lstrip("[") for entry in toc[1:]}
    missing = [n for n in listed if n not in headings]
    extra = [n for n in headings if n not in listed]
    different = [n for n in listed if n in headings and listed[n] != headings[n]]
    if missing:
        warnings.append("Contents only, no matching body section: " + ", ".join(missing))
    if extra:
        warnings.append("Body sections absent from contents: " + ", ".join(extra))
    if different:
        warnings.append(f"{len(different)} contents titles differ from the printed headings.")
    if len(headings) != len(sections):
        warnings.append("Duplicate section identifiers in body.")
    return {
        "schema_version": 2,
        "source": {
            "filename": raw["source"],
            "sha256": raw["sha256"],
            "docling": raw["docling"],
            "docling_parse": raw["docling_parse"],
        },
        "page_count": len(raw["pages"]),
        "metadata": metadata,
        "table_of_contents": toc,
        "removed_margins": removed,
        "preamble": preamble,
        "sections": sections,
        "warnings": warnings,
    }


def walk(blocks):
    for block in blocks:
        yield block
        if block["type"] == "faq":
            yield from walk(block["answer"])


def policy_blocks(doc):
    yield from walk(doc["preamble"])
    for section in doc["sections"]:
        yield from walk(section["blocks"])
