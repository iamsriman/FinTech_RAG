"""Build the reviewed local Stage 3 Chroma index and verify persistence."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from indexing.pipeline import DEFAULT_INPUT, DEFAULT_STORAGE, build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--storage-dir", type=Path, default=DEFAULT_STORAGE)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--download-model", action="store_true", help="Fetch missing pinned files")
    args = parser.parse_args()
    try:
        report = build(args.input_dir, args.storage_dir, args.batch_size, args.download_model)
    except Exception as error:
        parser.exit(1, f"Stage 3 failed: {type(error).__name__}: {error}\n")
    print(f"Verified {report['actual_count']} records in {report['processing_seconds']} s")
    print("Smoke checks:", report["smoke_summary"])
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    for result in report["smoke_tests"]:
        hit = result["hits"][0]
        src = hit["source"]
        print(
            f"{result['question']}\n  {src['source_filename']}, {src['section_heading']}, "
            f"pages {src['pages']} (distance {hit['cosine_distance']:.4f})"
        )
        print(" ", hit["chunk_id"])
        for item in hit["source_evidence"]:
            print(f"  p. {item['page']}  {item['value']}")
    print("Report:", args.storage_dir / "indexing_report.json")


if __name__ == "__main__":
    main()
