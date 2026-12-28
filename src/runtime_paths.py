"""The hosted entrypoint selects an isolated directory before importing the backend."""

from pathlib import Path
import os

for name, value in (
    ("OPENBLAS_NUM_THREADS", "1"),
    ("OMP_NUM_THREADS", "2"),
    ("MKL_NUM_THREADS", "2"),
    ("TOKENIZERS_PARALLELISM", "false"),
):
    os.environ.setdefault(name, value)

PROJECT = Path(__file__).resolve().parents[1]
HOSTED = os.environ.get("FINTECH_RUNTIME") == "hosted"
ROOT = PROJECT / "storage/hosted" if HOSTED else PROJECT
