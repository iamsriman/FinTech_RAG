"""Session-local Okapi BM25 and rank-only fusion on verified Stage 2 IDs."""

import math
import re
from collections import Counter, defaultdict
from copy import deepcopy

TOKEN = re.compile(
    r"[a-z][a-z0-9]*(?:[-+][a-z0-9]+)+|[a-z][a-z0-9]*|\d+(?:,\d{2,3})*(?:\.\d+)?%?|[₹$€£]"
)
MODES = ("semantic", "hybrid", "hybrid_rerank")


def tokens(text):
    for token in TOKEN.findall(re.sub(r"(?<=\d)\s+%", "%", text.lower())):
        yield token.replace(",", "")


def eligible(row):
    m = row["metadata"]
    if (
        m["index_eligible"] is not True
        or m["evidence_status"] != "unflagged"
        or any(m[k] for k in ("audit_flag_ids", "issue_types", "direct_flag_ids", "unknown_fields"))
    ):
        raise ValueError("Unsafe search candidate")


class BM25:
    """Positive Robertson IDF. Keep sparse postings in RAM for this small corpus."""

    def __init__(self, rows, *, terms=None):
        self.postings = defaultdict(dict)
        lengths = {}
        for cid, row in rows.items():
            eligible(row)
            if cid != row["chunk_id"]:
                raise ValueError("Mismatched lexical ID")
            freq = Counter(terms(row) if terms else tokens(row["embedding_text"]))
            lengths[cid] = freq.total()
            for term, count in freq.items():
                self.postings[term][cid] = count
        avg = sum(lengths.values()) / len(lengths)
        self.norm = {cid: 1.5 * (0.25 + 0.75 * n / avg) for cid, n in lengths.items()}

    def search(self, query, k):
        scores = Counter()
        for term in dict.fromkeys(tokens(query)):
            docs = self.postings.get(term)
            if docs:
                idf = math.log1p((len(self.norm) - len(docs) + 0.5) / (len(docs) + 0.5))
                for cid, f in docs.items():
                    scores[cid] += idf * f * 2.5 / (f + self.norm[cid])
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]


def fuse(rows, dense, lexical, k):
    """Each list contributes once per distinct ID. Break RRF ties by stable ID."""
    hits = {}
    for kind, ranking in (("vector", ((r["chunk_id"], r) for r in dense)), ("bm25", lexical)):
        seen = set()
        for cid, value in ranking:
            if cid in seen:
                continue
            seen.add(cid)
            eligible(rows[cid])
            if cid not in hits:
                hits[cid] = dict(
                    deepcopy(rows[cid]),
                    cosine_distance=None,
                    cosine_similarity=None,
                    bm25_score=None,
                    vector_rank=None,
                    bm25_rank=None,
                    rrf_score=0.0,
                )
            item = hits[cid]
            item[kind + "_rank"] = len(seen)
            item["rrf_score"] += 1 / (60 + len(seen))
            if kind == "vector":
                for key in ("cosine_distance", "cosine_similarity"):
                    item[key] = value[key]
            else:
                item["bm25_score"] = value
    out = sorted(hits.values(), key=lambda r: (-r["rrf_score"], r["chunk_id"]))[:k]
    for rank, item in enumerate(out, 1):
        item["rank"] = item["fusion_rank"] = rank
    return out
