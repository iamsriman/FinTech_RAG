"""Decode native text and ruled geometry with Docling's PDF backend."""

from importlib.metadata import version
from pathlib import Path

from docling.backend.docling_parse_backend import ThreadedDoclingParseDocumentBackend
from docling.datamodel.backend_options import ThreadedDoclingParseBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument


def extract(path: Path) -> dict:
    options = ThreadedDoclingParseBackendOptions(
        parser_threads=1,
        do_char_normalization=False,
        render_pages=True,  # Docling computes vector lines in this mode.
    )
    source = InputDocument(
        path, InputFormat.PDF, ThreadedDoclingParseDocumentBackend, backend_options=options
    )
    backend = source._backend  # Keep access to the pinned Docling internals here.
    if not source.valid or backend is None:
        raise ValueError("Docling could not load the PDF")
    pages = []
    try:
        for page in backend.iter_pages():
            if not page.is_valid():
                raise ValueError(f"Page {page.page_no}: {page.get_error_message()}")
            lines = [line.model_dump(mode="json") for line in page.get_shape_lines()]
            # One textline may span multiple table columns. Keep finer coordinates
            # on pages with vector rules, before any reading-order processing.
            words = page.get_segmented_page().word_cells if lines else []
            pages.append(
                {
                    "page": page.page_no,
                    "size": page.get_size().model_dump(mode="json"),
                    "cells": [cell.model_dump(mode="json") for cell in page.get_text_cells()],
                    "lines": lines,
                    "words": [word.model_dump(mode="json") for word in words],
                }
            )
    finally:
        backend.unload()
    pages.sort(key=lambda p: p["page"])
    if [p["page"] for p in pages] != list(range(1, source.page_count + 1)):
        raise ValueError("Incomplete or duplicate Docling page provenance")
    return {
        "source": path.name,
        "sha256": source.document_hash,
        "docling": version("docling"),
        "docling_parse": version("docling-parse"),
        "pages": pages,
    }
