"""Validate inputs, account for every source field and publish deterministic JSONL."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from .build import chunks
from .evidence import UNKNOWN, propagate
from .publication import publish
from .source import read_document


def load_inputs(directory):
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8-sig"))

    report = read("parsing_report.json")
    if report["failures"] or not report["documents"]:
        raise ValueError("A successful Stage 1 batch is required")
    logs = {}
    for name in ("glyphs", "heading_audit"):
        grouped = defaultdict(list)
        for line in (directory / f"{name}.jsonl").read_text(encoding="utf-8-sig").splitlines():
            record = json.loads(line)
            key = (record.pop("sha256"), record["document"])
            if name == "heading_audit":
                record.pop("document")
            grouped[key].append(record)
        logs[name] = grouped

    for entry in report["documents"]:
        filename = entry["file"]
        if Path(filename).name != filename:
            raise ValueError("Expected a source basename")
        doc = read(Path(filename).with_suffix(".json"))
        key = (doc["source"]["sha256"], doc["source"]["filename"])
        if key != (entry["sha256"], filename) or doc["page_count"] != entry["pages"]:
            raise ValueError(f"Source mismatch for {filename}")
        for name, log in logs.items():
            if log.pop(key, []) != doc["checks"][name]:
                raise ValueError(f"Stale {name} audit for {filename}")
        if (
            "review_findings" not in doc["checks"]
            or entry["review_findings"] != doc["checks"]["review_findings"]
        ):
            raise ValueError(f"Missing or stale visual review for {filename}")
        yield doc, entry
    if any(logs.values()):
        raise ValueError("Unaccounted Stage 1 audit entries")


def inventory(doc):
    """Build an independent inventory before any grouping or enrichment."""
    expected, flags = {}, set()

    def add(block, path):
        flags.update(
            f"{path}/evidence_flags/{i}" for i in range(len(block.get("evidence_flags", [])))
        )
        if block["type"] == "table":
            for r, row in enumerate(block["rows"]):
                expected[f"{path}/rows/{r}"] = (row, block["row_pages"][r])
        elif block["type"] == "faq":
            expected[path + "/question"] = (block["question"], block.get("page"))
            for i, a in enumerate(block["answer"]):
                add(a, f"{path}/answer/{i}")
        else:
            expected[path + "/text"] = (block["text"], block.get("page"))

    for i, s in enumerate(doc["sections"]):
        for j, b in enumerate(s["blocks"]):
            add(b, f"/sections/{i}/blocks/{j}")
    return expected, flags


def distribution(values):
    values = sorted(values)
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "min": values[0],
        "median": median(values),
        "p95": values[(95 * len(values) - 1) // 100],
        "max": values[-1],
        "below_300": sum(x < 300 for x in values),
        "300_to_450": sum(300 <= x <= 450 for x in values),
        "above_450": sum(x > 450 for x in values),
    }


def summarize(records, limit):
    meta = [r["metadata"] for r in records]
    return {
        "chunks": len(records),
        "eligible": sum(m["index_eligible"] for m in meta),
        "quarantined": sum(not m["index_eligible"] for m in meta),
        "tokens": distribution(m["token_count"] for m in meta),
        "eligible_tokens": distribution(m["token_count"] for m in meta if m["index_eligible"]),
        "oversized": [r["chunk_id"] for r in records if r["metadata"]["token_count"] > limit],
        "missing_metadata": dict(Counter(k for m in meta for k in m["unknown_fields"])),
        "quarantine_reasons": dict(Counter(k for m in meta for k in m["issue_types"])),
    }


def by_type(records, limit):
    return {
        kind: summarize([r for r in records if r["metadata"]["content_type"] == kind], limit)
        for kind in ("text", "faq", "table")
    }


def coverage(doc, groups, flags, records, limit):
    expected, flag_paths = inventory(doc)
    if flag_paths != {a["flag_pointer"] for a in flags.values()} or any(
        not a["direct_chunk_ids"] for a in flags.values()
    ):
        raise ValueError("Incomplete evidence flag mapping")
    review = Counter(
        reason
        for a in flags.values()
        if "glyph_id" not in a["stage1_flag"]
        for reason in a["stage1_flag"]["reasons"]
    )
    if review != doc["checks"]["review_findings"]:
        raise ValueError("Visual review flag count mismatch")
    observed = Counter()
    primary = Counter()
    items = defaultdict(list)
    for r in records:
        m = r["metadata"]
        if m["index_eligible"] and (
            m["audit_flag_ids"]
            or m["issue_types"]
            or UNKNOWN.search(r["embedding_text"])
            or m["token_count"] > limit
        ):
            raise ValueError("Unsafe eligible record")
        for atom in r["source_evidence"]:
            p = atom["pointer"]
            if expected[p] != (atom["value"], atom["page"]):
                raise ValueError(f"Source changed at {p}")
            observed[p] += 1
            if p not in m["context_pointers"]:
                primary[p] += 1
        if m["content_type"] != "text":
            items[m["origin_pointer"]].append(m["index_eligible"])
    if set(observed) != set(expected) or any(n != 1 for n in primary.values()):
        raise ValueError("Missing or repeated primary evidence")
    pages = {page for _, page in expected.values() if page is not None}
    result = {
        "source_pages": doc["page_count"],
        "body_pages": len(pages),
        "source_units": len(expected),
        "covered_units": len(observed),
        "context_reuses": sum(observed.values()) - len(observed),
        "flags": len(flags),
        "mapped_flags": sum(bool(v["direct_chunk_ids"]) for v in flags.values()),
        "sections": len(doc["sections"]),
        "subheadings": sum(
            u.kind == "subheading"
            for u in {u.path: u for g in groups for u in g.all_units()}.values()
        ),
        "cross_page_tables": sum(
            g.kind == "table" and len({u.page for u in g.all_units() if u.kind == "row"}) > 1
            for g in groups
        ),
        "cross_page_faqs": sum(
            g.kind == "faq" and len({u.page for u in g.all_units() if u.kind != "subheading"}) > 1
            for g in groups
        ),
        "table_rows_including_headers": sum("/rows/" in p for p in expected),
    }
    for kind in ("table", "faq"):
        keys = [g.path for g in groups if g.kind == kind]
        statuses = [items[k] for k in keys]
        if not all(statuses):
            raise ValueError(f"Missing {kind}")
        result[kind] = {
            "items": len(keys),
            "split": sum(len(x) > 1 for x in statuses),
            "eligible_only": sum(all(x) for x in statuses),
            "quarantined_only": sum(not any(x) for x in statuses),
            "mixed": sum(any(x) and not all(x) for x in statuses),
        }
    return result


def build_document(doc, budget):
    groups, flags = read_document(doc)
    propagate(groups, flags)
    records = [r for group in groups for r in chunks(doc, group, budget, flags)]
    for position, record in enumerate(records):
        record["metadata"]["source_order"] = position
    covered = coverage(doc, groups, flags, records, budget.limit)
    return records, list(flags.values()), covered


def run(directory, output, budget):
    documents = []
    records = []
    mapping = []
    for doc, entry in load_inputs(directory):
        rows, flags, cov = build_document(doc, budget)
        if (
            cov["faq"]["items"] != entry["faqs"]
            or cov["table"]["items"] != entry["tables"]
            or cov["sections"] != entry["sections"]
            or cov["subheadings"] != entry["subheadings"]
            or cov["cross_page_tables"] != entry["cross_page_tables"]
            or cov["cross_page_faqs"] != entry["cross_page_faqs"]
            or len(doc["checks"]["glyphs"]) != entry["unresolved_glyphs"]
        ):
            raise ValueError(f"Stage 1 inventory mismatch for {entry['file']}")
        documents.append(
            {
                "file": entry["file"],
                "sha256": entry["sha256"],
                "coverage": cov,
                **summarize(rows, budget.limit),
                "by_type": by_type(rows, budget.limit),
            }
        )
        records.extend(rows)
        mapping.extend(flags)
    ids = {r["chunk_id"] for r in records}
    if len(ids) != len(records) or len({a["flag_id"] for a in mapping}) != len(mapping):
        raise ValueError("Non-unique identifiers")
    total = Counter()
    for d in documents:
        total.update({k: v for k, v in d["coverage"].items() if isinstance(v, int)})
    covered = dict(total)
    for kind in ("table", "faq"):
        covered[kind] = {
            key: sum(d["coverage"][kind][key] for d in documents)
            for key in ("items", "split", "mixed", "eligible_only", "quarantined_only")
        }
    if not documents:
        raise ValueError("No Stage 1 documents")
    held = {r["chunk_id"] for r in records if not r["metadata"]["index_eligible"]}
    if any(not set(a["direct_chunk_ids"] + a["related_chunk_ids"]) <= held for a in mapping):
        raise ValueError("Flagged evidence in eligible set")
    report = {
        "schema_version": 1,
        "tokenizer": budget.describe(),
        "totals": {"documents": len(documents), **summarize(records, budget.limit)},
        "by_type": by_type(records, budget.limit),
        "coverage": covered,
        "flag_types": dict(
            Counter(reason for a in mapping for reason in a["stage1_flag"]["reasons"])
        ),
        "documents": documents,
    }
    publish(output, records, mapping, report)
    return report
