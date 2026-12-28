"""Human-readable projections of the structured JSON and run report."""

from collections import Counter

from .structure import policy_blocks, walk


def render_blocks(blocks):
    for block in walk(blocks):
        flags = block.get("evidence_flags", [])
        page = f"*p. {block['page']}*"
        if flags and block["type"] != "table":
            page += " †"
        if block["type"] == "table":

            def row(values):
                return "| " + " | ".join(v.replace("|", r"\|") for v in values) + " |"

            table = []
            flagged = {(f["row"], f["column"]) for f in flags if f["field"] == "rows"}
            for number, cells in zip(block["row_pages"], block["rows"], strict=True):
                annotated = [
                    v + (" †" if (len(table), c) in flagged else "") for c, v in enumerate(cells)
                ]
                table.append(row(annotated + [str(number) if table else "Source page"]))
            table.insert(1, row(["---"] * (len(block["rows"][0]) + 1)))
            yield f"Table starts on {page}\n\n" + "\n".join(table)
        elif block["type"] == "faq":
            yield f"### {block['id']}: {block['question']}  {page}"
        elif block["type"] == "subheading":
            yield f"### {block['text']}  {page}"
        else:
            marker = "- " if block["type"] == "list_item" and not block.get("ordered") else ""
            yield f"{marker}{block['text']}  {page}"


def markdown(doc):
    fields = doc["metadata"]
    title = fields.get("title", {}).get("text", doc["source"]["filename"])
    lines = [f"# {title}", f"Source file `{doc['source']['filename']}` · {doc['page_count']} pages"]
    for field in fields.values():
        if "label" in field:
            lines.append(f"**{field['label']}**  {field['text']}  *p. {field['page']}*")
    if doc["warnings"]:
        lines.append("## Review notes\n\n" + "\n".join("- " + w for w in doc["warnings"]))
    if doc.get("checks", {}).get("glyphs"):
        lines.append(
            "† Review flagged text or table cells before use. See evidence_flags in JSON for exact spans."
        )
    toc = doc["table_of_contents"]
    if toc:
        lines.append(f"## {toc[0]['text']}  *p. {toc[0]['page']}*")
        lines.append("\n".join(f"- `{e['text']}`  *p. {e['page']}*" for e in toc[1:]))
    if doc.get("checks", {}).get("heading_audit"):
        lines.append("## Verified body headings")
        lines.append(
            "\n".join(
                f"- {r['body_heading']}  *p. {r['body_page']}*"
                for r in doc.get("checks", {}).get("heading_audit", [])
                if r["body_page"]
            )
        )
    lines.append("---")
    lines.extend(render_blocks(doc["preamble"]))
    for section in doc["sections"]:
        lines.append(f"## {section['heading']}  *p. {section['page']}*")
        lines.extend(render_blocks(section["blocks"]))
    return "\n\n".join(lines) + "\n"


def summary(doc):
    blocks = list(policy_blocks(doc))
    return {
        "file": doc["source"]["filename"],
        "sha256": doc["source"]["sha256"],
        "pages": doc["page_count"],
        "sections": len(doc["sections"]),
        "subheadings": sum(b["type"] == "subheading" for b in blocks),
        "tables": sum(b["type"] == "table" for b in blocks),
        "faqs": sum(b["type"] == "faq" for b in blocks),
        "review_findings": doc["checks"].get("review_findings", {}),
        "glyph_status": doc["checks"]["glyph_status"],
        "rendered_squares": doc["checks"]["rendered_squares"],
        "irregular_amounts": doc["checks"]["irregular_amounts"],
        "heading_status": dict(Counter(r["status"] for r in doc["checks"]["heading_audit"])),
        "cross_page_faqs": sum(
            b["type"] == "faq" and any(a["page"] != b["page"] for a in b["answer"]) for b in blocks
        ),
        "cross_page_tables": sum(
            b["type"] == "table" and len(set(b["row_pages"])) > 1 for b in blocks
        ),
        "matching_pages": doc["checks"]["matching_pages"],
        "table_cells_checked": doc["checks"]["table_cells_checked"],
        "table_cell_mismatches": len(doc["checks"]["table_cell_mismatches"]),
        "unresolved_glyphs": sum(doc["checks"]["unresolved_glyphs_by_page"].values()),
        "warnings": doc["warnings"],
    }
