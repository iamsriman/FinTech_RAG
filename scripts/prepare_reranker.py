"""Explicitly fetch missing verified MiniLM files. Never download during retrieval."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retrieval.rerank import MODEL, REVISION, prepare

if __name__ == "__main__":
    prepare(download=True)
    print(f"Verified {MODEL} {REVISION}")
