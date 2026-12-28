"""Run the fixed Stage 4 dev and held-out retrieval evaluation."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retrieval.evaluation import OUTPUT, evaluate, write_report


if __name__ == "__main__":
    report = evaluate()
    write_report(report)
    print(json.dumps(report["summary"], indent=2))
    print("Reports:", OUTPUT)
