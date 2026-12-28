"""Run Stage 1 from any working directory."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ingestion.audit import audit
from ingestion.evidence import apply_review
from ingestion.export import markdown, summary
from ingestion.structure import structure


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_one(path, output, raw_dir):
    saved = raw_dir / f"{path.stem}.docling.json"
    if saved.exists():
        raw = json.loads(saved.read_text(encoding="utf-8"))
        if (
            raw["source"] != path.name
            or raw["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError(
                "PDF differs from archived extraction. Preserve both and use a new source filename."
            )
    else:
        from ingestion.extract import extract

        raw = extract(path)
        write_json(saved, raw)
    doc = structure(raw)
    audit(path, doc)
    review = ROOT / "storage/qa/reviewed_flags.json"
    if review.exists():
        apply_review(doc, json.loads(review.read_text(encoding="utf-8-sig")))
    else:
        doc["warnings"].append("Local visual review file unavailable. Automated checks only.")
    rendered = markdown(doc)
    write_json(output / f"{path.stem}.json", doc)
    (output / f"{path.stem}.md").write_text(rendered, encoding="utf-8")
    return summary(doc)


def run(paths, output, raw_dir, limited=False):
    output.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    documents, failures = [], []
    for path in paths:
        print(f"Parsing {path.name}", flush=True)
        try:
            documents.append(parse_one(path, output, raw_dir))
        except Exception as exc:
            failures.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})
            print(failures[-1], file=sys.stderr)
    totals = {"attempted": len(paths), "documents": len(documents), "failures": len(failures)}
    for key in (
        "rendered_squares",
        "irregular_amounts",
        "cross_page_tables",
        "cross_page_faqs",
        "pages",
        "sections",
        "subheadings",
        "tables",
        "faqs",
        "matching_pages",
        "table_cells_checked",
        "table_cell_mismatches",
        "unresolved_glyphs",
    ):
        totals[key] = sum(d[key] for d in documents)
    totals["warnings"] = sum(len(d["warnings"]) for d in documents)
    for category in ("heading_status", "glyph_status", "review_findings"):
        totals[category] = {
            key: sum(d[category].get(key, 0) for d in documents)
            for key in sorted({k for d in documents for k in d[category]})
        }
    report = {"totals": totals, "documents": documents, "failures": failures}
    name = "parsing_report.limit.json" if limited else "parsing_report.json"
    # Convenience indexes. Per-document JSON remains authoritative.
    suffix = ".limit" if limited else ""
    for key in ("glyphs", "heading_audit"):
        index = output / f"{key}{suffix}.jsonl"
        with index.open("w", encoding="utf-8") as stream:
            for item in documents:
                path = output / Path(item["file"]).with_suffix(".json").name
                checks = json.loads(path.read_text(encoding="utf-8"))["checks"]
                for record in checks[key]:
                    line = {"document": item["file"], "sha256": item["sha256"], **record}
                    stream.write(json.dumps(line, ensure_ascii=False) + "\n")
    write_json(output / name, report)
    print(totals)
    print(f"Report saved to {output / name}")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Process the first N PDFs in filename order")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    paths = sorted((ROOT / "data/raw").glob("*.pdf"), key=lambda p: p.name.casefold())
    if len(paths) < 6:
        parser.error(
            f"Expected six source PDFs in data/raw, found {len(paths)}. Add missing files."
        )
    return run(
        paths[: args.limit],
        ROOT / "data/processed",
        ROOT / "storage/extractions",
        limited=args.limit is not None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
