"""Read-only semantic, hybrid or reranked retrieval with page-attributed original evidence."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chunking.budget import Budget
from retrieval.search import session
from retrieval.cli import Parser, options, settings
from retrieval.conversation import standalone
from retrieval.rerank import PairTooLong


def render(result):
    print(f"Query: {result['query']}")
    print("Cosine distance (lower is closer). Evidence sufficiency has not been assessed.")
    ids = {item["chunk_id"]: key for key, item in result["context"]["sources"].items()}
    for hit in result["candidates"]:
        m = hit["metadata"]
        cid = hit["chunk_id"]
        scores = " ".join(
            f"{key}={hit[key]:.5f}"
            for key in ("cosine_distance", "bm25_score", "rrf_score", "rerank_score")
            if hit.get(key) is not None
        )
        print(f"\n#{hit['rank']}  {ids.get(cid,'-')}  {cid}  {scores}")
        print(f"{m['document_title']} | {m['source_filename']} | pages {m['pages']}")
        print(
            " | ".join(
                str(s)
                for s in (m["section_heading"], m["subsection_heading"], m["faq_id"], m["table_id"])
                if s
            )
        )
        for atom in hit["source_evidence"]:
            value = atom["value"]
            if isinstance(value, list):
                value = " | ".join(map(str, value))
            print(f"  p. {atom['page']}  {value}")
    print(f"\nRetrieval {result['latency_ms']} ms (excludes startup)")


def failure(args, code, message):
    if args.json:
        print(json.dumps({"error": {"code": code, "message": message}}))
    else:
        print(message, file=sys.stderr)
    return 1


def main():
    parser = Parser(description=__doc__)
    parser.add_argument("--query", required=True)
    options(parser)
    parser.add_argument("--json", action="store_true", help="Write a single UTF-8 JSON object")
    args = parser.parse_args()
    try:
        config = settings(args)
        query = standalone(args.query, args.previous_query, Budget())
    except ValueError:
        parser.error("Invalid query or candidate limits")
    except Exception:
        return failure(args, "configuration", "Cannot verify local tokenizer files.")
    try:
        with session() as search:
            result = search.retrieve(query, **config)
            result["original_query"] = args.query
    except PairTooLong:
        return failure(args, "invalid_query", "Shorten the question for the reranker.")
    except PermissionError:
        return failure(args, "permission", "Cannot access index, model or temporary directory.")
    except Exception:
        return failure(
            args, "retrieval", "Check the validated snapshot, index and local model files."
        )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    else:
        render(result)


if __name__ == "__main__":
    main()
