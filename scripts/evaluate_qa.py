"""Paired CPU evaluation. No provider traffic unless explicitly using the live runner."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, median
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scripts.evaluate_backend import mock
from generation.pipeline import generate
from generation.errors import GenerationError
from generation.prompt import passage
from retrieval.search import session
from retrieval.evaluation import score
from retrieval.conversation import standalone
from indexing.snapshot import ROOT

OUT = ROOT / "storage/qa/final"


def run_one(search, case, mode, complete=mock, context_k=5):
    start = perf_counter()
    q = standalone(case["query"], case["previous"], search.encoder.budget)
    result = search.retrieve(q, mode=mode, context_k=context_k)
    ids = [r["chunk_id"] for r in result["candidates"]]
    sources = result["context"]["sources"]
    ctx = [s["chunk_id"] for s in sources.values()]
    criteria = case["gold"]
    groups = [[x["chunk_id"] for x in g] for g in criteria]
    out = dict(
        id=case["id"],
        split=case["split"],
        kind=case["kind"],
        answerable=bool(groups),
        ids=ids,
        context=ctx,
        at={str(k): score(groups, ids, k) for k in (1, 3, 5, 10, 15)} if groups else {},
        complete_context=score(groups, ctx, 5)["complete"] if groups else None,
        exact=case.get("exact_id") in ctx,
        claims=0,
        grounded=0,
        linked=0,
        covered=0,
        correct=False,
        refused=False,
        error=False,
        retrieval_ms=result["latency_ms"],
    )
    before = perf_counter()
    try:
        ans = generate(result, complete=complete)
    except GenerationError as e:
        out.update(output=e.code, error=True)
    else:
        out.update(output=ans.status, refused=ans.status == "insufficient_evidence")
        covered = set()
        for claim in ans.claims:
            src = sources[claim.source_id]
            ref = ans.sources[claim.citation - 1]
            m = src["metadata"]
            linked = (
                ref.source_id == claim.source_id
                and ref.chunk_id == src["chunk_id"]
                and claim.page in ref.pages
                and all(
                    getattr(ref, k) == m[k]
                    for k in (
                        "source_filename",
                        "document_title",
                        "section_number",
                        "section_heading",
                        "subsection_number",
                        "faq_id",
                        "table_id",
                        "pages",
                    )
                )
            )
            exact = (
                linked
                and claim.excerpt in passage(src)["statements"]
                and any(
                    a["page"] == claim.page
                    and (
                        a["value"] == claim.excerpt
                        or (
                            isinstance(a["value"], list) and " | ".join(a["value"]) == claim.excerpt
                        )
                    )
                    for a in src["source_evidence"]
                )
            )
            out["claims"] += 1
            out["linked"] += int(linked)
            out["grounded"] += int(exact)
            for i, g in enumerate(criteria):
                if exact and any(
                    (v["chunk_id"], v["page"], v["excerpt"])
                    == (ref.chunk_id, claim.page, claim.excerpt)
                    for v in g
                ):
                    covered.add(i)
        out["covered"] = len(covered) / len(groups) if groups else 0
        wanted = "partially_answered" if case["kind"] == "partial" else "answered"
        out["correct"] = (
            (ans.status == wanted and out["covered"] == 1 and out["claims"] == out["grounded"])
            if groups
            else out["refused"]
        )
        out["answer"] = ans.model_dump()
    out["generation_ms"] = round(1000 * (perf_counter() - before), 2)
    out["total_ms"] = round(1000 * (perf_counter() - start), 2)
    return out


def summary(results):
    a = [r for r in results if r["answerable"]]
    neg = [r for r in results if not r["answerable"]]
    return dict(
        n=len(results),
        answerable=len(a),
        negative=len(neg),
        at=(
            {
                k: {
                    field: round(mean(r["at"][k][field] for r in a), 5)
                    for field in ("hit", "recall", "mrr", "complete")
                }
                for k in a[0]["at"]
            }
            if a
            else {}
        ),
        context=sum(r["complete_context"] for r in a),
        exact=sum(r["exact"] for r in a),
        correct=sum(r["correct"] for r in a),
        completeness=round(mean(r["covered"] for r in a), 5) if a else None,
        false_refusals=sum(r["refused"] for r in a),
        correct_refusals=sum(r["refused"] for r in neg),
        **{k: sum(r[k] for r in results) for k in ("claims", "grounded", "linked", "error")},
        **{
            k: round(median(r[k] for r in results), 2)
            for k in ("retrieval_ms", "generation_ms", "total_ms")
        },
    )


def write(results, path):
    report = {
        split: summary([r for r in results if r["split"] == split])
        for split in dict.fromkeys(r["split"] for r in results)
    }
    path.write_text(
        json.dumps(dict(results=results, summary=report), ensure_ascii=False), encoding="utf8"
    )
    for k, s in report.items():
        print(k, s["n"], s["correct"], s["context"], s["error"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode", choices=("hybrid", "semantic", "hybrid_rerank", "compare"), default="hybrid"
    )
    p.add_argument("--tag", choices=("before", "after"), default="after")
    p.add_argument("--split", choices=("development", "holdout", "faq", "all"), default="all")
    args = p.parse_args()
    cases = json.loads((OUT / "cases.json").read_bytes())
    selected = [c for c in cases if args.split == "all" or c["split"] == args.split]
    with session() as search:
        modes = ("hybrid", "semantic", "hybrid_rerank") if args.mode == "compare" else (args.mode,)
        for mode in modes:
            split = "holdout" if args.mode == "compare" and mode == "hybrid_rerank" else args.split
            search.retrieve("warm up", mode=mode)
            results = [
                run_one(search, case, mode)
                for case in selected
                if split == "all" or case["split"] == split
            ]
            write(results, OUT / f"{args.tag}-{mode}-{split}.json")


if __name__ == "__main__":
    main()
