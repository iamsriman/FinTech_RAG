"""Stage 2 filesystem failures must never expose a partial snapshot."""

from pathlib import Path

import pytest

from chunking import publication


def export(output):
    records = [
        {"chunk_id": "a", "metadata": {"index_eligible": True}},
        {"chunk_id": "b", "metadata": {"index_eligible": False}},
    ]
    mapping = [{"flag_id": "flag", "direct_chunk_ids": ["b"]}]
    report = {
        "totals": {"chunks": 2, "eligible": 1, "quarantined": 1},
        "coverage": {"flags": 1, "mapped_flags": 1},
    }
    publication.publish(output, records, mapping, report)


def test_active_snapshot_is_never_replaced(tmp_path):
    old = tmp_path / "old"
    export(old)
    original = {p.name: p.read_bytes() for p in old.iterdir()}
    with (old / "audit_mapping.jsonl").open("rb") as reader:
        with pytest.raises(publication.PublicationError, match="fresh --output-dir"):
            export(old)
        new = tmp_path / "new"
        export(new)
        assert reader.read() == original["audit_mapping.jsonl"]
    assert len(original) == 4
    for snapshot in (old, new):
        assert {p.name: p.read_bytes() for p in snapshot.iterdir()} == original


def test_permission_error_writing_mapping(tmp_path, monkeypatch):
    original = Path.open

    def deny_mapping(path, mode="r", *args, **kwargs):
        if mode == "x" and path.name == "audit_mapping.jsonl":
            raise PermissionError("access denied to audit_mapping.jsonl")
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_mapping)
    with pytest.raises(publication.PublicationError, match="access denied to audit_mapping"):
        export(tmp_path / "new")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "name", ["eligible.jsonl", "quarantined.jsonl", "audit_mapping.jsonl", "chunking_report.json"]
)
def test_corrupt_staged_file_prevents_publication(tmp_path, monkeypatch, name):
    validate = publication._validate

    def corrupt(stage, datasets, report):
        (stage / name).write_bytes(b"{}\n")
        validate(stage, datasets, report)

    monkeypatch.setattr(publication, "_validate", corrupt)
    with pytest.raises(publication.PublicationError, match="Staged"):
        export(tmp_path / "new")
    assert not list(tmp_path.iterdir())


def test_failed_commit_preserves_empty_destination(tmp_path, monkeypatch):
    output = tmp_path / "new"
    output.mkdir()

    def locked(stage, destination):
        assert len(list(stage.iterdir())) == 4
        assert destination == output
        raise PermissionError("sharing violation")

    monkeypatch.setattr(Path, "rename", locked)
    with pytest.raises(publication.PublicationError, match="sharing violation"):
        export(output)
    assert list(tmp_path.iterdir()) == [output]
    assert not list(output.iterdir())


def test_competing_publication_is_preserved(tmp_path, monkeypatch):
    output = tmp_path / "new"
    commit = publication._commit

    def competing_writer(stage, destination, empty_directory):
        destination.mkdir()
        (destination / "audit_mapping.jsonl").write_bytes(b"another run")
        commit(stage, destination, empty_directory)

    monkeypatch.setattr(publication, "_commit", competing_writer)
    with pytest.raises(publication.PublicationError, match="fresh --output-dir"):
        export(output)
    assert list(tmp_path.iterdir()) == [output]
    assert [p.read_bytes() for p in output.iterdir()] == [b"another run"]
