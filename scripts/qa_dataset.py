"""Compile PDF-checked labels without consulting search ranks. Local files only."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import sys

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chunking.budget import Budget
from indexing.snapshot import DEFAULT_INPUT, ROOT, load_snapshot
from ingestion.verify_tables import check_tables
from retrieval.benchmark import norm
from audit_backend import audit, require

OUT = ROOT / "storage/qa/final"


def unsuffix(s):
    return re.sub(r"\s*\([^()]*\b(?:case|query|inquiry) \d+\)\s*$", "", s)


def identity(r):
    m = r["metadata"]
    a = r["source_evidence"]
    if m["content_type"] == "faq":
        return (
            m["document_id"],
            m["section_number"],
            unsuffix(a[0]["value"]),
            a[1]["value"].split(" [Reference ")[0],
        )
    return (r["chunk_id"],)


def build():
    inventory = audit()
    rows = load_snapshot(DEFAULT_INPUT, Budget())
    held = list(map(json.loads, (DEFAULT_INPUT / "quarantined.jsonl").read_bytes().splitlines()))
    lookup = {}
    variants = defaultdict(list)
    for i, r in enumerate(rows + held):
        m = r["metadata"]
        if i < len(rows):
            variants[identity(r)].append(i)
        if m["content_type"] == "faq":
            key = m["source_filename"], m["faq_id"]
            require(key not in lookup, "FAQ duplicate")
            lookup[key] = r
    counts = Counter()
    pages = {}
    issues = []
    for file in sorted((ROOT / "data/raw").glob("sample_*.pdf")):
        doc = json.loads((ROOT / "data/processed" / (file.stem + ".json")).read_bytes())
        with pymupdf.open(file) as pdf:
            checked, bad = check_tables(pdf, doc)
            counts["cells"] += checked
            require(not bad, "cell geometry or content")
            for n, page in enumerate(pdf, 1):
                # The PDF's ZapfDingbats I renders a square, not a currency symbol.
                spans = (
                    s
                    for b in page.get_text("dict", flags=0)["blocks"]
                    for line in b.get("lines", [])
                    for s in line["spans"]
                )
                pages[file.name, n] = norm(
                    "".join(
                        s["text"].replace("I", "■") if s["font"] == "ZapfDingbats" else s["text"]
                        for s in spans
                    )
                )
        for section in doc["sections"]:
            filename = file.name
            if norm(section["heading"]) not in pages[filename, section["page"]]:
                issues.append((filename, section["page"], "heading", section["number"]))
            for b in section["blocks"]:
                if b["type"] == "table":
                    counts["cross_page_tables"] += len(set(b["row_pages"])) > 1
                    require(all(len(row) == len(b["rows"][0]) for row in b["rows"]), "row width")
                if b["type"] != "faq":
                    continue
                counts["faq"] += 1
                r = lookup[file.name, b["id"]]
                m = r["metadata"]
                counts["eligible" if m["index_eligible"] else "excluded"] += 1
                atoms = r["source_evidence"]
                require(
                    m["section_number"] == section["number"]
                    and atoms[0]["type"] == "question"
                    and [a["value"] for a in atoms]
                    == [b["question"]] + [a["text"] for a in b["answer"]]
                    and len(atoms) > 1
                    and sorted({a["page"] for a in atoms}) == m["pages"],
                    "FAQ boundaries",
                )
                counts["cross_page_faq"] += len(m["pages"]) > 1
                if norm(b["id"]) not in pages[file.name, b["page"]]:
                    issues.append((file.name, b["page"], "faq id", b["id"]))
                for a in atoms:
                    counts["faq_atoms"] += 1
                    if norm(a["value"]) not in pages[file.name, a["page"]]:
                        issues.append((file.name, a["page"], a["type"], a["pointer"]))
    require(counts["faq"] == len(lookup) == 600, "FAQ inventory")
    for r in rows + held:
        m = r["metadata"]
        atoms = r["source_evidence"]
        if m["content_type"] == "table":
            header = next(a for a in atoms if a["type"] == "row")
            require(header["pointer"].endswith("/rows/0"), "missing column headings")
        for a in atoms:
            if (
                isinstance(a["value"], str)
                and a["type"] != "question"
                and m["content_type"] == "text"
            ):
                counts["text_atoms"] += 1
                if norm(a["value"]) not in pages[m["source_filename"], a["page"]]:
                    issues.append((m["source_filename"], a["page"], "text", a["pointer"]))

    def group(spec):
        result = []
        for position in spec.split("|"):
            i, j = map(int, position.split("."))
            for index in variants[identity(rows[i])]:
                row = rows[index]
                m = row["metadata"]
                a = row["source_evidence"][j]
                val = a["value"]
                excerpt = " | ".join(val) if isinstance(val, list) else val
                require(
                    norm(excerpt.replace(" | ", "") if isinstance(val, list) else excerpt)
                    in pages[m["source_filename"], a["page"]],
                    f"PDF gold {position}",
                )
                result.append(
                    dict(
                        chunk_id=row["chunk_id"],
                        page=a["page"],
                        excerpt=excerpt,
                        file=m["source_filename"],
                        section=m["section_number"],
                        heading=m["section_heading"],
                        title=m["document_title"],
                        faq=m["faq_id"],
                        table=m["table_id"],
                    )
                )
        return result

    cases = []
    split = "development"
    for line in (ROOT / "evaluation/qa_cases.tsv").read_text(encoding="utf8").splitlines():
        if line.startswith("# holdout"):
            split = "holdout"
        if not line or line.startswith("#"):
            continue
        kind, need, q, *prev = line.split("\t")
        cases.append(
            dict(
                id=f"QA{len(cases)+1:03}",
                split=split,
                kind=kind,
                query=q,
                previous=prev,
                gold=[] if need == "-" else [group(g) for g in need.split(",")],
            )
        )
    for i, row in enumerate(rows):
        m = row["metadata"]
        if m["content_type"] == "faq":
            cases.append(
                dict(
                    id=m["source_filename"] + "-" + m["faq_id"],
                    split="faq",
                    kind="faq",
                    query=row["source_evidence"][0]["value"],
                    previous=[],
                    gold=[group(f"{i}.1")],
                    exact_id=row["chunk_id"],
                )
            )
    OUT.mkdir(exist_ok=True, parents=True)
    summary = dict(
        inventory=inventory,
        checked=dict(counts),
        unmatched=issues,
        splits=dict(Counter(c["split"] for c in cases)),
        faq_families=len({identity(r) for r in rows if r["metadata"]["content_type"] == "faq"}),
    )
    (OUT / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    require(not issues, "Unmatched original PDF spans. See audit.json.")
    (OUT / "cases.json").write_text(json.dumps(cases), encoding="utf8")
    print(
        dict(counts),
        summary["splits"],
        summary["faq_families"],
        Counter(i[2] for i in issues),
        issues[:4],
    )
    return cases


if __name__ == "__main__":
    build()
