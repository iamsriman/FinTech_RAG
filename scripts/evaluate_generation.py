"""Offline integration evaluation. Does not call OpenRouter or read the API key."""

import json
import math
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generation.errors import GenerationError
from generation.pipeline import generate
from retrieval.evaluation import load_cases
from retrieval.search import session

OUT = ROOT / "storage/stage5"


def scripted(fixture):
    """Replay a manually selected source and zero-based statement, or abstain."""

    def complete(messages):
        request = json.loads(messages[1]["content"])
        if fixture is None:
            return json.dumps(
                {
                    "status": "insufficient_evidence",
                    "claims": [],
                    "unsupported_portions": [request["question"]],
                }
            )
        source, index, *missing = fixture
        quote = request["evidence"][source]["statements"][index]
        return json.dumps(
            {
                "status": "partially_answered" if missing else "answered",
                "claims": [{"source_id": source, "excerpt": quote}],
                "unsupported_portions": missing,
            }
        )

    return complete


def check_answer(case, reply, sources):
    groups = case["gold_groups"]
    correct_refs = grounded = 0
    selected = set()
    for claim in reply.claims:
        ref = reply.sources[claim.citation - 1]
        original = sources[claim.source_id]
        meta = original["metadata"]
        same = ref.source_id == claim.source_id and ref.chunk_id == original["chunk_id"]
        same = same and all(
            getattr(ref, key) == meta[key]
            for key in (
                "source_filename",
                "document_title",
                "section_number",
                "section_heading",
                "pages",
                "subsection_number",
                "table_id",
                "faq_id",
            )
        )
        correct_refs += int(same and any(ref.chunk_id in g for g in groups))
        units = [atom["value"] for atom in original["source_evidence"]]
        grounded += int(
            same
            and any(
                claim.excerpt == (" | ".join(value) if isinstance(value, list) else value)
                for value in units
            )
        )
        selected.add(ref.chunk_id)
    covered = sum(bool(selected.intersection(group)) for group in groups)
    return {
        "grounded_excerpts": grounded,
        "gold_citations": correct_refs,
        "claim_count": len(reply.claims),
        "covered_groups": covered,
        "complete_gold": bool(groups) and covered == len(groups) and reply.status == "answered",
    }


def summarize(results):
    times = sorted(r["latency_ms"] for r in results)
    scored = [r for r in results if r["status"] == "answerable"]
    negative = [r for r in results if r["status"] != "answerable"]
    return {
        "cases": len(results),
        "answerable": len(scored),
        "complete_gold": sum(r.get("complete_gold", False) for r in scored),
        "partial": sum(r["outcome"] == "partially_answered" for r in scored),
        "abstained_answerable": sum(r["outcome"] == "insufficient_evidence" for r in scored),
        "no_eligible_gold": len(negative),
        "correct_refusals": sum(r["outcome"] == "insufficient_evidence" for r in negative),
        "errors": sum("error" in r for r in results),
        "claims": sum(r.get("claim_count", 0) for r in results),
        "gold_citations": sum(r.get("gold_citations", 0) for r in results),
        "grounded_excerpts": sum(r.get("grounded_excerpts", 0) for r in results),
        "median_ms": round(median(times), 3),
        "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
    }


def main():
    cases, _ = load_cases()
    fixtures = json.loads((ROOT / "evaluation/generation_fixtures.json").read_bytes())
    assert set(fixtures) == {c["id"] for c in cases}
    results = []
    start = perf_counter()
    with session() as search:
        setup = perf_counter() - start
        for case in cases:
            started = perf_counter()
            item = {k: case[k] for k in ("id", "question", "split", "status")}
            result = search.retrieve(case["question"], mode="semantic", diverse=False)
            sources = result["context"]["sources"]
            try:
                answer = generate(result, complete=scripted(fixtures[case["id"]]))
                elapsed = perf_counter() - started
                item.update(
                    outcome=answer.status,
                    reply=answer.model_dump(),
                    **check_answer(case, answer, sources)
                )
            except GenerationError as error:
                elapsed = perf_counter() - started
                item.update(outcome="error", error=error.code)
            item.update(latency_ms=round(elapsed * 1000, 3), retrieval_ms=result["latency_ms"])
            results.append(item)
    summary = {s: summarize([r for r in results if r["split"] == s]) for s in ("dev", "test")}
    report = {
        "mode": "offline scripted responses with live local retrieval",
        "live_api_calls": 0,
        "setup_seconds": round(setup, 3),
        "limits": "Fixtures use reviewed Stage 4 results. Complete gold is a coverage proxy, not model accuracy. Grounded excerpts check exact attribution, not entailment.",
        "summary": summary,
        "cases": results,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "offline_evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
