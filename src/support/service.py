"""One shared read-only session. Network calls run outside the retrieval lock."""

import atexit
from collections import deque
from contextlib import ExitStack
from threading import RLock
from time import monotonic

import streamlit as st

from generation import client, pipeline
from generation.errors import GenerationError
from generation.validation import PERSONAL, PRIVATE
from indexing.pipeline import DEFAULT_STORAGE
from indexing.snapshot import DEFAULT_INPUT, MANIFEST
from indexing.encoder import CACHE, MODEL_FILES
from retrieval.search import session


def check_files():
    paths = [DEFAULT_INPUT / name for name in MANIFEST]
    paths += [CACHE / name for name in MODEL_FILES]
    paths.extend(
        [DEFAULT_STORAGE / "indexing_report.json", DEFAULT_STORAGE / "chroma/chroma.sqlite3"]
    )
    if not all(p.is_file() and p.stat().st_size for p in paths):
        raise GenerationError("retrieval")


class Engine:
    def __init__(self):
        self.lock = RLock()
        self.stack = ExitStack()
        self.search = self.stack.enter_context(session())
        self.budget = self.search.encoder.budget
        atexit.register(self.close)

    def retrieve(self, question, **kwargs):
        with self.lock:
            return self.search.retrieve(question, **kwargs)

    def close(self):
        with self.lock:
            atexit.unregister(self.close)
            self.stack.close()


@st.cache_resource(show_spinner=False, on_release=lambda e: e.close())
def engine():
    return Engine()


class Rate:
    def __init__(self):
        self.requests = deque()
        self.lock = RLock()

    def allow(self, recent):
        with self.lock:
            now = monotonic()
            recent[:] = [t for t in recent if now - t < 60]
            while self.requests and now - self.requests[0] >= 60:
                self.requests.popleft()
            if len(recent) >= 4 or len(self.requests) >= 8:
                raise GenerationError("rate_limit")
            recent.append(now)
            self.requests.append(now)


@st.cache_resource
def limiter():
    return Rate()


def settings():
    if client.ENV.is_file():
        return None
    try:
        return {k: str(v) for k, v in st.secrets["openrouter"].items()}
    except Exception:
        raise GenerationError("configuration") from None


def answer(question, previous, mode, recent):
    if not question.strip() or len(question) > 600:
        raise GenerationError("invalid_query")
    if PRIVATE.search(question) or PERSONAL.search(question):
        raise GenerationError("sensitive")
    limiter().allow(recent)
    token = client.host_settings.set(settings())
    try:
        client.credentials()
        try:
            shared = engine()
        except Exception:
            raise GenerationError("retrieval") from None
        return pipeline.ask(question, previous=previous, engine=shared, mode=mode)
    finally:
        client.host_settings.reset(token)
