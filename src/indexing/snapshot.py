"""Validate the reviewed Stage 2 batch before loading the encoder or database."""

import hashlib
import json
from collections import Counter
from runtime_paths import ROOT, HOSTED

from chunking.evidence import UNKNOWN
from chunking.source import stable_id

# Digest-pinned ID-only projections for authorized hosting. Full local checks remain mandatory.
SERVING = {
    "quarantined.jsonl": "c88295552bf4e74b17f70b64805ad68b7478db26f75582360c06d9ec6d142c4a",
    "audit_mapping.jsonl": "c0ee3018b7953af52294b84c084a95720896d9aa6eb532dc67f5efeb285c29ec",
}
DEFAULT_INPUT = ROOT / "data/chunks/validated-stage2"
EXPECTED = 542
# This Stage 2 format has a report but no checksum sidecar. Pin the reviewed
# publication independently so editing both a file and its counts cannot pass.
MANIFEST = {
    "eligible.jsonl": "f1d6f7496307b8f3dfea1955f9ee9d3f7b0307b13cc05ac2251a76dd42ef0b8b",
    "quarantined.jsonl": "fdf626de7eb3d2ff72ef68ece1a5b906f44a052f1593f91ebd90a446a08510ea",
    "audit_mapping.jsonl": "66ecea11f318054d9256a9817cb275c82b52c0422b07a90bbb034ced23be4e32",
    "chunking_report.json": "bc544e4628cad1f0ae35ec21afd8fc0f1563457e4d22273157234f1e41c89ffb",
}


def check_record(row, budget):
    meta = row["metadata"]
    text, evidence = row["embedding_text"], row["source_evidence"]
    if (
        meta["index_eligible"] is not True
        or meta["evidence_status"] != "unflagged"
        or any(
            meta[k] != []
            for k in ("audit_flag_ids", "direct_flag_ids", "issue_types", "unknown_fields")
        )
        or not text.strip()
        or not evidence
        or UNKNOWN.search(text)
    ):
        raise ValueError(f"Ineligible record: {row['chunk_id']}")
    if row["chunk_id"] != stable_id("chunk", meta["source_sha256"], meta["content_type"], evidence):
        raise ValueError("Evidence does not match the stable chunk ID")
    count = budget.count(text)
    if count != meta["token_count"] or count > budget.limit:
        raise ValueError(f"Unsafe token count for {row['chunk_id']}")


def load_snapshot(directory, budget):
    def verified(name):
        data = (directory / name).read_bytes()
        expected = (
            SERVING.get(name, MANIFEST[name])
            if HOSTED and directory == DEFAULT_INPUT
            else MANIFEST[name]
        )
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Stage 2 checksum mismatch for {name}. Use a reviewed export.")
        return data

    report = json.loads(verified("chunking_report.json"))
    totals, coverage = report["totals"], report["coverage"]
    if (
        report["schema_version"] != 1
        or report["tokenizer"] != budget.describe()
        or (totals["documents"], totals["chunks"], totals["eligible"], totals["quarantined"])
        != (6, 1048, EXPECTED, 506)
        or coverage["mapped_flags"] != 751
        or coverage["flags"] != coverage["mapped_flags"]
        or coverage["covered_units"] != coverage["source_units"]
    ):
        raise ValueError("Incompatible or incomplete Stage 2 report")

    # Only IDs and status checks from the excluded set survive validation.
    held = set()
    for line in verified("quarantined.jsonl").splitlines():
        item = json.loads(line)
        if item["metadata"]["index_eligible"] is not False or item["chunk_id"] in held:
            raise ValueError("Invalid quarantine inventory")
        held.add(item["chunk_id"])
    flags = set()
    for line in verified("audit_mapping.jsonl").splitlines():
        flag = json.loads(line)
        targets = set(flag["direct_chunk_ids"] + flag["related_chunk_ids"])
        if not flag["direct_chunk_ids"] or not targets <= held or flag["flag_id"] in flags:
            raise ValueError("Unaccounted audit flag or eligible evidence marked for review")
        flags.add(flag["flag_id"])
    if len(held) != totals["quarantined"] or len(flags) != coverage["mapped_flags"]:
        raise ValueError("Stage 2 exclusion inventory mismatch")

    rows = list(map(json.loads, verified("eligible.jsonl").splitlines()))
    ids = {r["chunk_id"] for r in rows}
    if len(ids) != EXPECTED or len(rows) != EXPECTED or ids & held:
        raise ValueError("Missing, duplicated or quarantined chunk ID")
    for row in rows:
        check_record(row, budget)
    sources = Counter(
        (r["metadata"]["source_filename"], r["metadata"]["source_sha256"]) for r in rows
    )
    if sources != {(d["file"], d["sha256"]): d["eligible"] for d in report["documents"]}:
        raise ValueError("Stage 2 source inventory mismatch")
    return rows
