"""Fixed dense baseline. Each gold group is one need with interchangeable citations."""

import hashlib
import json
import math
from statistics import mean, median
from time import perf_counter

from chunking.budget import Budget, MODEL, REVISION
from indexing.encoder import QUERY_PREFIX
from indexing.snapshot import DEFAULT_INPUT, ROOT, load_snapshot
from indexing.store import COLLECTION
from .index import OUTPUT, VECTOR_SHA256
from .search import CONTEXT_K, TOP_K, session

QUESTIONS = ROOT / "evaluation/questions.json"
KS = (1, 3, 5, 10, 15)


def load_cases():
    cases = json.loads(QUESTIONS.read_bytes())
    rows = {r["chunk_id"]: r["metadata"] for r in load_snapshot(DEFAULT_INPUT, Budget())}
    by_split = {"dev": set(), "test": set()}
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate case ID")
    for case in cases:
        groups = case["gold_groups"]
        if case["status"] not in {"answerable", "unsupported", "quarantined_only", "uncertain"}:
            raise ValueError("Invalid case status")
        if (case["status"] == "answerable") != bool(groups):
            raise ValueError("Gold evidence must be provided only for answerable cases")
        seen = set()
        for group in groups:
            if not group or not set(group) <= rows.keys() or seen.intersection(group):
                raise ValueError(f"Invalid or overlapping alternatives for {case['id']}")
            seen.update(group)
        by_split[case["split"]].update(seen)
    if by_split["dev"] & by_split["test"]:
        raise ValueError("Gold IDs overlap between development and test")
    return cases, rows


def score(groups, ranked_ids, k):
    """Macro recall counts distinct needs. MRR uses the first relevant result."""
    ranks = {cid: rank for rank, cid in reversed(list(enumerate(ranked_ids[:k], 1)))}
    first = [min((ranks[cid] for cid in group if cid in ranks), default=0) for group in groups]
    best = min((rank for rank in first if rank), default=0)
    return {
        "hit": float(bool(best)),
        "recall": sum(bool(rank) for rank in first) / len(groups),
        "mrr": 1 / best if best else 0.0,
        "complete": float(all(first)),
    }


def summarize(results):
    scored = [r for r in results if r["status"] == "answerable"]
    times = sorted(r["latency_ms"] for r in results)
    metrics = {}
    for k in KS:
        samples = [score(r["gold_groups"], r["ranked_ids"], k) for r in scored]
        metrics[str(k)] = {name: round(mean(s[name] for s in samples), 6) for name in samples[0]}
    negative = {}
    for status in ("unsupported", "quarantined_only", "uncertain"):
        cases = [r for r in results if r["status"] == status]
        if cases:
            negative[status] = {
                "count": len(cases),
                "nonempty_contexts": sum(bool(r["context_ids"]) for r in cases),
                "mean_first_distance": mean(r["cosine_distances"][0] for r in cases),
            }
    return {
        "answerable": len(scored),
        "metrics": metrics,
        "unscored": negative,
        "latency_ms": {
            "median": median(times),
            "p95": times[math.ceil(0.95 * len(times)) - 1],
            "mean": mean(times),
            "max": max(times),
        },
    }


def evaluate():
    cases, rows = load_cases()
    results = []
    start = perf_counter()
    with session() as search:
        startup = perf_counter() - start
        for case in cases:
            response = search.retrieve(case["question"], mode="semantic", diverse=False)
            hits = response["candidates"]
            results.append(
                {
                    **case,
                    "ranked_ids": [r["chunk_id"] for r in hits],
                    "cosine_distances": [r["cosine_distance"] for r in hits],
                    "context_ids": {
                        key: src["chunk_id"] for key, src in response["context"]["sources"].items()
                    },
                    "latency_ms": response["latency_ms"],
                }
            )
    keys = (
        "source_filename",
        "document_title",
        "section_number",
        "section_heading",
        "subsection_number",
        "subsection_heading",
        "pages",
        "page_start",
        "page_end",
        "content_type",
        "faq_id",
        "table_id",
    )
    referenced = {cid for c in cases for group in c["gold_groups"] for cid in group}
    referenced.update(cid for r in results for cid in r["ranked_ids"])
    return {
        "model": MODEL,
        "revision": REVISION,
        "query_prefix": QUERY_PREFIX,
        "collection": COLLECTION,
        "distance": "cosine",
        "top_k": TOP_K,
        "context_k": CONTEXT_K,
        "questions_sha256": hashlib.sha256(QUESTIONS.read_bytes()).hexdigest(),
        "vectors_sha256": VECTOR_SHA256,
        "startup_seconds": round(startup, 3),
        "summary": {s: summarize([r for r in results if r["split"] == s]) for s in ("dev", "test")},
        "cases": results,
        "sources": {cid: {k: rows[cid][k] for k in keys} for cid in sorted(referenced)},
    }


def citation(report, cid):
    m = report["sources"][cid]
    ident = m["subsection_number"] or m["section_number"]
    pages = ", ".join(map(str, m["pages"]))
    faq = f" {m['faq_id']}" if m["faq_id"] else ""
    return f"{m['source_filename']} §{ident}{faq} p. {pages}"


def markdown(report):
    lines = [
        "# Stage 4 dense retrieval baseline",
        "",
        f"{MODEL} at revision {REVISION} on CPU. The unfiltered {COLLECTION} cosine search "
        f"returns {TOP_K} candidates and up to {CONTEXT_K} context entries. Lower distance is closer.",
        "",
        "Run from the repository root in PowerShell.",
        "",
        "~~~powershell",
        r".\.venv\Scripts\python.exe -X utf8 scripts\evaluate_retrieval.py",
        r'.\.venv\Scripts\python.exe -X utf8 scripts\retrieve.py --query "What happens when I close an FD within 7 days?" --top-k 15 --context-k 5 --json',
        "~~~",
        "",
        "Each gold group requires one matching ID. Alternatives within a group are interchangeable. "
        "Hit measures any match. Recall is the mean fraction of groups covered per question. "
        "MRR uses the reciprocal rank of the first match, or zero outside K. Complete requires every group. "
        "Only answerable cases enter these means. Both splits use the same fixed settings.",
        "",
        f"Session setup took {report['startup_seconds']:.3f} s. Timings below include preprocessing, "
        "query embedding, Chroma search, hit checks and context construction. They exclude session "
        "setup, CLI output and scoring. The first query is included.",
        "",
    ]
    for split, summary in report["summary"].items():
        lines.append("")
        cases = [c for c in report["cases"] if c["split"] == split]
        latency = summary["latency_ms"]
        lines.extend(
            [
                f"## {split} · {summary['answerable']} answerable of {len(cases)}",
                "",
                f"Median {latency['median']:.2f} ms, p95 {latency['p95']:.2f} ms.",
                "",
                "| K | Hit | Recall | MRR | Complete |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for k, m in summary["metrics"].items():
            lines.append(
                f"| {k} | {m['hit']:.4f} | {m['recall']:.4f} | {m['mrr']:.4f} | {m['complete']:.4f} |"
            )
        lines += [
            "",
            "### Answerable questions and expected citations",
            "",
            "Each row shows one example per required group, the number of additional accepted IDs "
            "and the earliest matching rank per group. A dash means no match in 15 candidates.",
            "",
            "| Case | Question | Expected source examples | First ranks |",
            "|---|---|---|---|",
        ]
        for case in cases:
            groups = case["gold_groups"]
            if not groups:
                continue
            refs = [
                citation(report, g[0]) + (f" (+{len(g) - 1})" if len(g) > 1 else "")
                for g in groups
            ]
            ranks = [
                next((str(i) for i, cid in enumerate(case["ranked_ids"], 1) if cid in g), "-")
                for g in groups
            ]
            lines.append(
                f"| {case['id']} | {case['question']} | {' / '.join(refs)} | {' / '.join(ranks)} |"
            )
        lines += ["", "### Cases with incomplete evidence in the first five", ""]
        for case in cases:
            if not case["gold_groups"]:
                continue
            missing = [
                g for g in case["gold_groups"] if not set(g).intersection(case["ranked_ids"][:5])
            ]
            if missing:
                gold = " and ".join(citation(report, group[0]) for group in missing)
                first = citation(report, case["ranked_ids"][0])
                lines.append(
                    f"- {case['id']} · {case['question']} First hit {first}. Missing group examples include {gold}."
                )
        lines += [
            "",
            "### Cases without eligible gold evidence",
            "",
            "| Case | Status | Question | First candidate | Distance | Context count |",
            "|---|---|---|---|---:|---:|",
        ]
        for case in cases:
            if not case["gold_groups"]:
                lines.append(
                    f"| {case['id']} | {case['status']} | {case['question']} | "
                    f"{citation(report, case['ranked_ids'][0])} | {case['cosine_distances'][0]:.4f} | {len(case['context_ids'])} |"
                )
    lines += [
        "",
        "## Interpretation",
        "",
        "Dense nearest-neighbor search returns candidates even for unsupported requests. There is no "
        "abstention decision. A close match may omit a required condition or refer to a different "
        "product. Similar FAQ variants can occupy several ranks and cross-document comparisons "
        "can miss one side. No quarantined content is used as gold evidence or returned in results.",
        "",
        "This small manually labelled sample estimates retrieval coverage only. Alternative "
        "citations may be incomplete. Inspect retrieval_evaluation.json for every rank, distance, "
        "question, group of eligible IDs and source reference. Only the staged corpus was evaluated.",
    ]
    return "\n".join(lines) + "\n"


def write_report(report):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "retrieval_evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUTPUT / "retrieval_evaluation.md").write_text(markdown(report), encoding="utf-8")
