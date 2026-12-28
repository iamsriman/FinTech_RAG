"""Offline paired retrieval and generation harness. No provider calls."""

import json
import sys
from pathlib import Path
from statistics import mean, median
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from generation.errors import GenerationError
from generation.pipeline import generate
from generation.prompt import passage
from retrieval.benchmark import cases_and_rows, references, ROOT, with_holdout
from retrieval.evaluation import score, KS
from retrieval.conversation import standalone
from retrieval.ranking import MODES, tokens
from retrieval.search import session

OUT = ROOT / "storage/final"


def mock(messages):
    """A deliberately simple, single-statement test double. No gold access."""
    payload = json.loads(messages[-1]["content"])
    q = payload["question"]
    keys = set(tokens(q)) - set(
        "the is how a for i to of are if what can my do from with an it when which".split()
    )
    candidates = []
    for sid, p in payload["evidence"].items():
        for statement in p["statements"]:
            cues = (
                statement + " " + p.get("faq_question", "") + " " + " ".join(p.get("columns", []))
            )
            candidates.append((len(keys.intersection(tokens(cues))), sid, statement))
    overlap, sid, excerpt = max(candidates, key=lambda c: c[0])
    if overlap < 2:
        return json.dumps(dict(status="insufficient_evidence", claims=[], unsupported_portions=[q]))
    return json.dumps(
        dict(
            status="answered",
            claims=[dict(source_id=sid, excerpt=excerpt)],
            unsupported_portions=[],
        )
    )


def measure(case, result, refs):
    start = perf_counter()
    ids = [r["chunk_id"] for r in result["candidates"]]
    sources = result["context"]["sources"]
    metrics = dict(
        id=case["id"],
        split=case["split"],
        status=case["status"],
        ranked_ids=ids,
        retrieval_ms=result["latency_ms"],
        claims=0,
        citations=0,
        grounded=0,
        correct=False,
    )
    try:
        answer = generate(result, complete=mock)
    except GenerationError as e:
        metrics.update(output=e.code)
    else:
        metrics.update(output=answer.status)
        covered = set()
        for claim in answer.claims:
            metrics["claims"] += 1
            ref = answer.sources[claim.citation - 1]
            src = sources[claim.source_id]
            m = src["metadata"]
            linked = (
                ref.chunk_id == src["chunk_id"]
                and ref.source_id == claim.source_id
                and claim.page in ref.pages
                and all(
                    getattr(ref, k) == m[k]
                    for k in (
                        "source_filename",
                        "document_title",
                        "section_number",
                        "pages",
                        "faq_id",
                        "table_id",
                    )
                )
            )
            exact = linked and claim.excerpt in passage(src)["statements"]
            metrics["citations"] += int(linked)
            metrics["grounded"] += int(exact)
            for j, choices in enumerate(refs):
                gold = choices.get(ref.chunk_id)
                if (
                    exact
                    and gold
                    and (gold["page"], gold["expected"]) == (claim.page, claim.excerpt)
                ):
                    covered.add(j)
        metrics["correct"] = (
            (answer.status == "answered" and len(covered) == len(refs) and bool(refs))
            if refs
            else answer.status == "insufficient_evidence"
        )
    metrics["generation_ms"] = round(1000 * (perf_counter() - start), 3)
    if refs:
        metrics["at"] = {k: score(case["gold_groups"], ids, k) for k in KS}
        metrics["reviewed5"] = score([list(g) for g in refs], ids, 5)["complete"]
    return metrics


def summary(rows):
    gold = [r for r in rows if "at" in r]
    neg = [r for r in rows if "at" not in r]
    tm = sorted(r["retrieval_ms"] for r in rows)
    return dict(
        answerable=len(gold),
        negative=len(neg),
        metrics={
            k: {
                m: round(mean(r["at"][k][m] for r in gold), 5)
                for m in ("hit", "recall", "mrr", "complete")
            }
            for k in KS
        },
        reviewed_complete5=sum(r["reviewed5"] for r in gold),
        incomplete5=[r["id"] for r in gold if not r["at"][5]["complete"]],
        median_ms=round(median(tm), 2),
        context_complete=sum(r["context_complete"] for r in gold),
        median_total_ms=round(median(r["end_to_end_ms"] for r in rows), 2),
        p95_ms=tm[(95 * len(tm) - 1) // 100],
        mock_generation_median_ms=round(median(r["generation_ms"] for r in rows), 2),
        mock_correct=sum(r["correct"] for r in gold),
        mock_refusals=sum(r["correct"] for r in neg),
        mock_errors=sum(
            r["output"] not in ("answered", "partially_answered", "insufficient_evidence")
            for r in rows
        ),
        **{key: sum(r[key] for r in rows) for key in ("citations", "claims", "grounded")}
    )


def main():
    cases, rows = cases_and_rows()
    cases = with_holdout(cases, rows)
    refs = references(cases, rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gold.json").write_text(
        json.dumps(dict(cases=cases, references=refs), indent=2), encoding="utf8"
    )
    with session() as search:
        for mode in MODES:
            warmup = search.retrieve("Warm up", mode=mode)
            results = []
            for case in cases:
                started = perf_counter()
                previous = case.get("previous")
                q = standalone(
                    case["question"], [previous] if previous else [], search.encoder.budget
                )
                response = search.retrieve(q, mode=mode, top_k=15, context_k=5)
                result = measure(case, response, refs[case["id"]])
                result["end_to_end_ms"] = round((perf_counter() - started) * 1000, 3)
                result["context_ids"] = [
                    s["chunk_id"] for s in response["context"]["sources"].values()
                ]
                if case["gold_groups"]:
                    result["context_complete"] = score(
                        case["gold_groups"], result["context_ids"], 5
                    )["complete"]
                results.append(result)
            report = dict(
                mode=mode,
                mocked=True,
                warmup_ms=warmup["latency_ms"],
                cases=results,
                summary={
                    s: summary([r for r in results if r["split"] == s])
                    for s in ("dev", "review", "blind")
                },
            )
            (OUT / (mode + ".json")).write_text(json.dumps(report, indent=2), encoding="utf8")
            print(mode, report["summary"]["blind"], flush=True)


if __name__ == "__main__":
    main()
