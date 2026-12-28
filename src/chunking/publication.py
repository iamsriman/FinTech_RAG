"""Publish a complete Stage 2 snapshot with one same-volume directory rename."""

import json
import os
from pathlib import Path
from uuid import uuid4


class PublicationError(RuntimeError):
    """A validated snapshot could not be published at the requested path."""


def _validate(stage, datasets, report):
    """Read back every staged record against the pipeline's validated inventory."""
    names = set(datasets) | {"chunking_report.json"}
    if {p.name for p in stage.iterdir()} != names:
        raise ValueError("Incomplete or unexpected staged files")
    saved = json.loads((stage / "chunking_report.json").read_bytes())
    if saved != report:
        raise ValueError("Staged report differs from the computed report")
    totals, coverage = saved["totals"], saved["coverage"]
    if (
        totals["chunks"] != totals["eligible"] + totals["quarantined"]
        or coverage["mapped_flags"] != coverage["flags"]
    ):
        raise ValueError("Inconsistent report counts")
    counts = {
        "eligible.jsonl": totals["eligible"],
        "quarantined.jsonl": totals["quarantined"],
        "audit_mapping.jsonl": coverage["mapped_flags"],
    }
    for name, expected in datasets.items():
        if len(expected) != counts[name]:
            raise ValueError(f"Report count mismatch for {name}")
        with (stage / name).open("rb") as stream:
            for i, item in enumerate(expected, 1):
                line = stream.readline()
                if not line.endswith(b"\n") or json.loads(line) != item:
                    raise ValueError(f"Staged {name} differs at line {i}")
            if stream.read(1):
                raise ValueError(f"Unexpected extra data in {name}")


def _commit(stage, output, empty_directory):
    # Windows cannot rename onto even an empty directory. rmdir can only
    # remove an empty placeholder and fails if a competing writer filled it.
    placeholder = os.name == "nt" and empty_directory
    if placeholder:
        output.rmdir()
    try:
        stage.rename(output)
    except OSError:
        if placeholder:
            output.mkdir(exist_ok=True)
        raise


def publish(output: Path, records, mapping, report):
    """Keep prior exports immutable. Only a fresh or empty destination is accepted."""
    datasets = {
        "eligible.jsonl": [r for r in records if r["metadata"]["index_eligible"]],
        "quarantined.jsonl": [r for r in records if not r["metadata"]["index_eligible"]],
        "audit_mapping.jsonl": mapping,
    }
    stage = output.parent / f".stage2-{uuid4().hex}.staging"
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        exists = output.exists()
        if output.is_symlink() or output.is_junction() or (
            exists and (not output.is_dir() or any(output.iterdir()))
        ):
            raise FileExistsError("Destination must be a new or empty directory")
        # A TemporaryDirectory uses mode 0700, which on Windows can leave
        # owner-only ACLs on files moved out of it. Inherit from the parent.
        stage.mkdir()
        try:
            for name, items in datasets.items():
                with (stage / name).open("x", encoding="utf-8", newline="\n") as stream:
                    for item in items:
                        stream.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
            with (stage / "chunking_report.json").open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
                stream.write("\n")
            _validate(stage, datasets, report)
            _commit(stage, output, exists)
        except Exception as error:
            # Clean only this run's unpublished files. Never touch the destination.
            try:
                for name in (*datasets, "chunking_report.json"):
                    (stage / name).unlink(missing_ok=True)
                stage.rmdir()
            except OSError as cleanup:
                raise PublicationError(
                    f"Publication to {output} failed ({error}). Could not clean staging "
                    f"directory {stage} ({cleanup}). Use a fresh --output-dir."
                ) from error
            raise
    except (OSError, ValueError) as error:
        raise PublicationError(
            f"Cannot publish Stage 2 to {output}: {error}. Existing exports were preserved. "
            "Choose a fresh --output-dir in a writable folder. For a sharing violation, "
            "close any handles to the staging directory and retry."
        ) from error
