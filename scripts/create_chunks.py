"""Stage 2 reads the completed Stage 1 batch and writes local JSONL."""

import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chunking.budget import Budget
from chunking.pipeline import run
from chunking.publication import PublicationError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download-tokenizer",
        action="store_true",
        help="Allow downloading missing pinned tokenizer and config files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New or empty export directory (default: data/chunks/run-<unique ID>)",
    )
    args = parser.parse_args()
    output = args.output_dir or ROOT / "data/chunks" / f"run-{uuid4().hex}"
    try:
        report = run(ROOT / "data/processed", output, Budget(download=args.download_tokenizer))
    except PublicationError as error:
        parser.exit(1, f"{error}\n")
    result = {k: report[k] for k in ("totals", "coverage")}
    print(json.dumps({"output_dir": str(output.absolute()), **result}, indent=2))


if __name__ == "__main__":
    main()
