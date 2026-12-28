"""Verified semantic baseline with optional rank fusion and CPU reranking."""

import math
import re
from contextlib import contextmanager
from functools import lru_cache
from threading import Lock
from time import perf_counter

import runtime_paths
import numpy as np

from chunking.budget import Budget
from indexing import store
from indexing.encoder import Encoder, QUERY_PREFIX, check_vectors, prepare_model
from indexing.snapshot import EXPECTED
from .index import open_index
from .ranking import MODES, BM25, fuse
from .rerank import rerank
from .understanding import cues, content
from .understanding import corrected, expanded, facets, prioritize, definition, relevance

TOP_K = 15
CONTEXT_K = 5
MODEL_LOCK = Lock()


def clean_query(query, budget):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must contain non-whitespace text")
    clean = " ".join(query.split())
    # WordPiece can turn a very long unbroken string into a single [UNK].
    if len(clean) > 4096:
        raise ValueError("Query exceeds the 4096-character safety limit")
    if any(ord(c) < 32 or ord(c) == 127 for c in clean):
        raise ValueError("Query contains an unsupported control character")
    count = budget.count(QUERY_PREFIX + clean)
    if count > budget.limit:
        raise ValueError(
            f"Query uses {count} tokens including the instruction. Limit is {budget.limit}."
        )
    return clean


def check_limits(top_k, context_k):
    if type(top_k) is not int or not 1 <= top_k <= EXPECTED:
        raise ValueError(f"top-k must be between 1 and {EXPECTED}")
    if type(context_k) is not int or not 1 <= context_k <= EXPECTED:
        raise ValueError(f"context-k must be between 1 and {EXPECTED}")


@lru_cache(maxsize=1)
def _load_encoder():
    prepare_model()
    return Encoder(Budget())


def get_encoder():
    with MODEL_LOCK:
        return _load_encoder()


def faq_keys(item):
    """Ignore only known boilerplate IDs for scheduling, never for rendering."""
    m = item["metadata"]
    if m["content_type"] != "faq":
        return None
    values = [a["value"] for a in item["source_evidence"]]
    if len(values) < 2 or not all(isinstance(v, str) for v in values):
        return None
    question = re.sub(r"\s*\([^()]*\b(?:case|query|inquiry) \d+\)\s*$", "", values[0])
    answer = re.sub(r"\s*\[Reference [^\]]+\]\.?\s*$", "", values[1])
    base = (m["document_id"], m["section_number"], m["subsection_number"], question, answer)
    # Ancillary codes may differ. Retain the exact variant if space permits.
    tail = tuple(
        re.sub(
            r"\b(?:WLT-CAT|SAV-CAT|PL|WLTH-SEBI|PAY-REC|CC-BILL|SAV-AUD|PL-VAL|SEC-LOG|KYC-SEC-DIR)-\d+\b|"
            r"(?<=Clearing Switch node )\d+\.$",
            "<id>",
            v,
        )
        for v in values[2:]
    )
    return base + tail, base + tuple(values[2:])


def diversify(candidates):
    groups, exact = set(), set()
    deferred = []
    for hit in candidates:
        keys = faq_keys(hit)
        if keys:
            family, variant = keys
            if variant in exact:
                continue
            exact.add(variant)
            # Defer identical primary answers across operational variants.
            # Keep all variants available for a direct case search.
            # Secondary approval levels are case-specific, so schedule a
            # different primary answer first without erasing this variant.
            family = tuple(v for v in family if not str(v).startswith("Exception criteria:"))
            if family in groups:
                deferred.append(hit)
                continue
            groups.add(family)
        yield hit
    yield from deferred


def make_context(candidates, limit, *, diverse=True):
    sources = {}
    seen = set()
    for item in diversify(candidates) if diverse else candidates:
        cid = item["chunk_id"]
        if cid in seen:
            continue
        seen.add(cid)
        source_id = f"S{len(sources) + 1}"
        sources[source_id] = {
            "chunk_id": cid,
            "rank": item["rank"],
            "metadata": item["metadata"],
            "source_evidence": item["source_evidence"],
        }
        if len(sources) == limit:
            break
    return {"sufficiency": "not_assessed", "sources": sources}


def verified_hits(data, rows, vectors, query_vector, top_k):
    fields = [data[k][0] for k in ("ids", "distances", "documents", "metadatas")]
    if any(len(field) != top_k for field in fields):
        raise ValueError("Incomplete Chroma response")
    candidates, seen = [], set()
    for cid, distance, text, metadata in zip(*fields, strict=True):
        row = rows.get(cid)
        if row is None or metadata != store.pack(row) or text != row["embedding_text"]:
            raise ValueError("Unrecognized or inconsistent search evidence")
        similarity = 1.0 - float(distance)
        if not math.isclose(similarity, float(np.dot(vectors[cid], query_vector)), abs_tol=1e-5):
            raise ValueError("Inconsistent cosine distance")
        if cid in seen:
            continue
        seen.add(cid)
        if candidates and distance < candidates[-1]["cosine_distance"]:
            raise ValueError("Chroma returned out-of-order distances")
        candidates.append(
            {
                "rank": len(candidates) + 1,
                "cosine_distance": float(distance),
                "cosine_similarity": similarity,
                **store.unpack(cid, text, metadata),
            }
        )
    return candidates


class Retriever:
    def __init__(self, col, rows, vectors, encoder):
        self._collection = col
        self._rows = rows
        self._vectors = vectors
        self.encoder = encoder
        self._lexical = None
        self._body = None

    def retrieve(
        self,
        query,
        top_k=None,
        context_k=CONTEXT_K,
        *,
        mode="hybrid",
        vector_k=15,
        bm25_k=15,
        fused_k=20,
        diverse=True,
    ):
        start = perf_counter()
        if mode not in MODES:
            raise ValueError("Unknown retrieval mode")
        check_limits(vector_k, bm25_k)
        check_limits(fused_k, context_k)
        if top_k is None:
            top_k = vector_k if mode == "semantic" else fused_k
        check_limits(top_k, context_k)
        dense_k = top_k if mode == "semantic" else vector_k
        text = clean_query(query, self.encoder.budget)
        fixed = corrected(text)
        lexical = expanded(fixed)
        search_text = fixed
        if definition(fixed):
            search_text = lexical
        vector = check_vectors(self.encoder.encode([search_text], queries=True), 1)
        data = self._collection.query(
            query_embeddings=vector,
            n_results=dense_k,
            include=["distances", "documents", "metadatas"],
        )
        ranked = verified_hits(data, self._rows, self._vectors, vector[0], dense_k)
        if mode != "semantic":
            if self._lexical is None:
                self._body = BM25(self._rows, terms=lambda r: cues(" ".join(content(r))))
                self._lexical = BM25(self._rows)
            words = self._lexical.search(lexical, bm25_k)
            pool = fuse(self._rows, ranked, words, dense_k + bm25_k)
            # Deepen default searches when the pool is repetitive or no strong
            # direct statement was found. Respect explicit non-default budgets.
            parts = facets(fixed)
            if (vector_k, bm25_k) == (15, 15) and (
                len(parts) > 1
                or len({(faq_keys(r)[0][3:5] if faq_keys(r) else r["chunk_id"]) for r in pool[:10]})
                < 6
                or max((relevance(fixed, r) for r in pool[:5]), default=0) < 0.75
            ):
                # Reuse the verified query vector. Extra lexical searches cover
                # requests with separate subjects, without filtering by document.
                depth = min(40, len(self._rows))
                data = self._collection.query(
                    query_embeddings=vector,
                    n_results=depth,
                    include=["distances", "documents", "metadatas"],
                )
                ranked = verified_hits(data, self._rows, self._vectors, vector[0], depth)
                words = self._lexical.search(lexical, depth)
                if len(parts) > 1:
                    for part in parts:
                        words.extend(self._lexical.search(expanded(part), bm25_k))
                pool = fuse(self._rows, ranked, words, len(words) + depth)
            anchors = []
            if (vector_k, bm25_k) == (15, 15):
                # One normalized body-first lexical vote per independent
                # request. Keep the original RRF and cosine diagnostics.
                for part in parts:
                    keys = cues(part)
                    matches = self._body.search(" ".join(sorted(keys)), 3)
                    for cid, score in matches:
                        terms = cues(" ".join(content(self._rows[cid])))
                        if len(terms & keys) >= 2 and not definition(part):
                            anchors.append(cid)
                            if not any(hit["chunk_id"] == cid for hit in pool):
                                extra = fuse(self._rows, [], [(cid, score)], 1)[0]
                                extra.update(
                                    fusion_rank=None,
                                    rrf_score=None,
                                    bm25_rank=None,
                                    bm25_score=None,
                                    body_score=score,
                                )
                                pool.append(extra)
                            break
            ordered = prioritize(fixed, pool, anchors)
            # Reserve room for supporting evidence before the fusion cutoff.
            ranked = list(diversify(ordered))[:fused_k] if diverse else ordered[:fused_k]
            for position, hit in enumerate(ranked, 1):
                hit["rank"] = position
            if mode == "hybrid_rerank":
                ranked = rerank(search_text, ranked)
            ranked = ranked[:top_k]
        context = make_context(ranked, context_k, diverse=diverse)
        return {
            "query": text,
            "original_query": query,
            "search_query": search_text,
            "lexical_query": lexical,
            "mode": mode,
            "top_k": top_k,
            "context_k": context_k,
            "candidates": ranked,
            "context": context,
            "latency_ms": round((perf_counter() - start) * 1000, 3),
        }


@contextmanager
def session():
    with open_index(Budget()) as (col, rows, vectors):
        yield Retriever(col, rows, vectors, get_encoder())
