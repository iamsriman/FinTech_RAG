"""Read-only cross-stage provenance audit for the supplied six-document batch."""

import sys
import hashlib
import json
from collections import Counter
from pathlib import Path
import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chunking.pipeline import load_inputs, inventory
from chunking.budget import Budget
from indexing.snapshot import ROOT, DEFAULT_INPUT, load_snapshot
from indexing.encoder import prepare_model
from retrieval.index import open_index, inventory as index_files
from retrieval.rerank import prepare


def require(condition, label):
    if not condition:
        raise ValueError("Integrity mismatch: " + label)


def resolve(doc, pointer):
    for key in pointer.strip("/").split("/"):
        doc = doc[int(key)] if isinstance(doc, list) else doc[key]
    return doc


def audit():
    budget = Budget()
    rows = load_snapshot(DEFAULT_INPUT, budget)

    def read(name):
        return list(map(json.loads, (DEFAULT_INPUT / name).read_bytes().splitlines()))

    held = read("quarantined.jsonl")
    mapping = read("audit_mapping.jsonl")
    totals = Counter()
    per_file = {}
    expected_files = {f"sample_{i}.pdf" for i in range(1, 7)}
    require({p.name for p in (ROOT / "data/raw").glob("*.pdf")} == expected_files, "PDF inventory")
    for doc, entry in load_inputs(ROOT / "data/processed"):
        name = entry["file"]
        expected_files.remove(name)
        path = ROOT / "data/raw" / name
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        require(sha == doc["source"]["sha256"], "PDF digest")
        with pymupdf.open(path) as pdf:
            require(
                len(pdf) == doc["page_count"]
                and not pdf.needs_pass
                and all(p.rect.width > 0 for p in pdf),
                "pages",
            )
        archive = json.loads(
            (ROOT / "storage/extractions" / (path.stem + ".docling.json")).read_bytes()
        )
        require(
            (archive["source"], archive["sha256"], len(archive["pages"]))
            == (name, sha, doc["page_count"]),
            "archive",
        )
        units, flags = inventory(doc)
        seen = set()
        for row in rows + held:
            m = row["metadata"]
            if m["source_filename"] != name:
                continue
            require(m["source_sha256"] == sha, "chunk SHA")
            for atom in row["source_evidence"]:
                ptr = atom["pointer"]
                require(units[ptr] == (atom["value"], atom["page"]), "source atom")
                section = doc["sections"][int(ptr.split("/")[2])]
                require(
                    (section["number"], section["heading"], section["page"])
                    == (m["section_number"], m["section_heading"], m["section_page"]),
                    "section",
                )
                seen.add(ptr)
        require(seen == units.keys(), "content coverage")
        for record in mapping:
            if record["source_filename"] == name:
                ptr = record["flag_pointer"]
                require(
                    record["source_sha256"] == sha and resolve(doc, ptr) == record["stage1_flag"],
                    "audit flag",
                )
                flags.remove(ptr)
        require(not flags, "unmapped flag")
        counts = Counter(b["type"] for s in doc["sections"] for b in s["blocks"])
        data = dict(
            pages=doc["page_count"],
            sections=len(doc["sections"]),
            subheadings=counts["subheading"],
            faqs=counts["faq"],
            tables=counts["table"],
            unresolved_glyphs=sum(
                g["classification"] == "unresolved" for g in doc["checks"]["glyphs"]
            ),
        )
        require(all(entry[k] == n for k, n in data.items()), "Stage 1 counts")
        per_file[name] = data
        totals.update(data)
    require(not expected_files, "missing source")
    return dict(
        files=per_file, totals=dict(totals), eligible=len(rows), held=len(held), flags=len(mapping)
    )


if __name__ == "__main__":
    result = audit()
    prepare_model()
    prepare()
    path = ROOT / "storage/stage3/chroma"
    before = index_files(path)
    with open_index(Budget()) as (_, rows, vectors):
        result.update(indexed=len(rows), vectors=len(vectors))
    require(index_files(path) == before, "persistent index changed")
    print(json.dumps(result, indent=2))
