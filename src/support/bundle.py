"""Unpack a trusted operator's digest-pinned, private serving bundle only."""

import hashlib
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

MAX = 350 * 1024**2


def install(archive, expected, root):
    if not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("Missing artifact digest")
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Artifact verification failed")
    with tempfile.TemporaryDirectory(dir=root.parent) as work, zipfile.ZipFile(archive) as z:
        if sum(e.file_size for e in z.infolist()) > MAX or len(z.infolist()) > 64:
            raise ValueError("Artifact limits exceeded")
        stage = Path(work) / "stage"
        for entry in z.infolist():
            name = entry.filename
            if (
                not name.startswith(
                    (
                        "storage/stage3/",
                        "storage/ms-marco-MiniLM-L6-v2/",
                        "storage/bge-small-en-v1.5/",
                        "data/chunks/validated-stage2/",
                    )
                )
                or not re.fullmatch(r"[\w./-]+", name)
                or any(p in ("", ".", "..") for p in name.split("/"))
            ):
                raise ValueError("Invalid archive path")
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(entry) as inp, target.open("xb") as out:
                shutil.copyfileobj(inp, out)
        (stage / ".verified").write_text(expected, encoding="ascii")
        if root.exists():
            raise ValueError("Refusing to replace existing installation")
        stage.rename(root)


def restore(url, expected, root):
    import httpx2

    if root.exists():
        if (root / ".verified").read_text("ascii") != expected:
            raise ValueError("Restart with a fresh host")
        return
    if urlsplit(url).scheme != "https" or not urlsplit(url).hostname:
        raise ValueError("Use a private HTTPS URL")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as work:
        archive = Path(work) / "runtime.zip"
        with httpx2.Client(follow_redirects=False, trust_env=False, timeout=90) as http:
            with http.stream("GET", url) as response, archive.open("xb") as out:
                response.raise_for_status()
                for data in response.iter_bytes():
                    if out.tell() + len(data) > MAX:
                        raise ValueError("Oversized archive")
                    out.write(data)
        install(archive, expected, root)
