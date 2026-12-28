"""Structure-aware packing with complete prefixes measured on every candidate."""

from itertools import groupby

from .evidence import UNKNOWN, text_bundles
from .source import stable_id


def metadata(doc, group):
    fields = doc["metadata"]
    source = doc["source"]
    section = group.section

    def field(name):
        return fields.get(name, {}).get("text") or None

    # Classification is the only category supplied by these documents.
    sub = next((u for u in group.context if u.kind == "subheading"), None)
    return {
        "document_id": field("document_code") or source["sha256"],
        "document_code": field("document_code"),
        "document_title": field("title"),
        "category": field("classification"),
        "category_source": "metadata.classification",
        "source_filename": source["filename"],
        "source_sha256": source["sha256"],
        "section_number": section["number"],
        "section_heading": section["heading"],
        "section_page": section["page"],
        "subsection_number": group.subsection,
        "subsection_heading": sub.value if sub else None,
        "parent_section": (
            {"number": section["number"], "heading": section["heading"]}
            if sub or group.kind != "text"
            else None
        ),
        "content_type": group.kind,
        "faq_id": group.faq_id,
        "table_id": (
            stable_id("table", source["sha256"], group.path) if group.kind == "table" else None
        ),
        "origin_pointer": group.path,
    }


def render(meta, group, units):
    lines = [meta["document_title"] or "[unknown title]", meta["section_heading"]]
    for u in group.context + units + group.after:
        if u.kind == "question":
            lines.append(f"{group.faq_id or '[unknown FAQ]'}: {u.value}")
        else:
            lines.append(u.text())
    return "\n".join(lines)


def pack(bundles, measure, budget):
    """Avoid splitting small groups. Balance longer runs at whole boundaries."""
    if not bundles:
        yield []
        return
    whole = [u for b in bundles for u in b]
    if measure(whole) <= budget.target or len(bundles) == 1:
        yield whole
        return
    # Fit to 450, then move a whole paragraph to the tail if that improves
    # balance. Never create artificial overlap to meet a lower bound.
    runs = []
    current = []
    for bundle in bundles:
        if current and measure([u for b in current + [bundle] for u in b]) > budget.target:
            runs.append(current)
            current = []
        current.append(bundle)
    runs.append(current)
    if len(runs) > 1:
        left, right = runs[-2:]

        def size(run):
            return measure([u for b in run for u in b])

        while len(left) > 1 and size(right) < 300:
            candidate = [left[-1]] + right
            if size(candidate) > budget.target or size(left[:-1]) <= size(right):
                break
            right.insert(0, left.pop())
    for run in runs:
        yield [u for b in run for u in b]


def partitions(group, measure, budget):
    if group.kind == "faq":
        # Repeat only the question when the full answer cannot fit.
        if measure(group.units) <= budget.limit:
            yield group.units
        else:
            yield from pack([[u] for u in group.units], measure, budget)
        return
    bundles = text_bundles(group.units) if group.kind == "text" else [[u] for u in group.units]
    context_issue = any(u.issues for u in group.context + group.after)

    def held(bundle):
        return context_issue or any(u.issues for u in bundle)

    for _, run in groupby(bundles, key=held):
        yield from pack(list(run), measure, budget)


def chunks(doc, group, budget, flags):
    meta = metadata(doc, group)
    required = [
        "document_title",
        "document_code",
        "category",
        "source_filename",
        "section_heading",
        "section_number",
        "section_page",
    ]
    if group.kind == "faq":
        required.append("faq_id")
    unknown = [key for key in required if meta[key] is None]

    def measure(units):
        return budget.count(render(meta, group, units))

    parts = list(partitions(group, measure, budget))
    for i, part in enumerate(parts, 1):
        evidence = group.context + part + group.after
        # An answer fragment cannot clear an issue in another part of the same FAQ.
        decision = group.all_units() if group.kind == "faq" else evidence
        direct = {fid for u in evidence for fid in u.direct}
        related = {fid for u in decision for fid in u.direct | u.related} - direct
        reasons = {reason for u in decision for reason in u.issues}
        text = render(meta, group, part)
        count = budget.count(text)
        if UNKNOWN.search(text):
            reasons.add("unresolved_glyph")
        if count > budget.limit:
            # Atomic rows and inseparable conditions remain intact for inspection.
            reasons.add("oversized_atomic_evidence")
        if len(parts) > 1 and group.kind == "faq":
            reasons.add("split_faq_requires_full_answer")
        if direct or related:
            reasons.update(
                r for fid in direct | related for r in flags[fid]["stage1_flag"]["reasons"]
            )
        pages = sorted({u.page for u in evidence if isinstance(u.page, int)})
        missing = unknown.copy()
        if any("unknown_page" in u.issues for u in evidence):
            missing.append("page")
            pages = []
        if missing:
            reasons.add("missing_metadata")
        original = [u.original() for u in evidence]
        block_ids = list(
            dict.fromkeys(
                u.path.split("/rows/")[0] if u.kind == "row" else u.path.rsplit("/", 1)[0]
                for u in evidence
            )
        )
        cid = stable_id("chunk", meta["source_sha256"], group.kind, original)
        for fid in sorted(direct):
            flags[fid]["direct_chunk_ids"].append(cid)
        for fid in sorted(related):
            flags[fid]["related_chunk_ids"].append(cid)
        yield {
            "chunk_id": cid,
            "source_evidence": original,
            "embedding_text": text,
            "metadata": {
                **meta,
                "part": i,
                "parts": len(parts),
                "block_ids": block_ids,
                "pages": pages,
                "page_start": min(pages, default=None),
                "page_end": max(pages, default=None),
                "context_pointers": [u.path for u in group.context + group.after],
                "token_count": count,
                "unknown_fields": missing,
                "issue_types": sorted(reasons),
                "audit_flag_ids": sorted(direct | related),
                "direct_flag_ids": sorted(direct),
                "evidence_status": "quarantined" if reasons else "unflagged",
                "index_eligible": not reasons,
            },
        }
