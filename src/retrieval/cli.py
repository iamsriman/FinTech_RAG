"""Shared, machine-readable CLI controls for both search and generation."""

import argparse
import json
import sys
from .ranking import MODES
from .search import check_limits


class Parser(argparse.ArgumentParser):
    def error(self, message):
        if "--json" in sys.argv:
            print(
                json.dumps(
                    {"error": {"code": "arguments", "message": "Invalid arguments. See --help."}}
                )
            )
            self.exit(2)
        super().error(message)


def options(parser):
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    parser.add_argument(
        "--top-k", type=int, help="Maximum final hits. Defaults to vector-k or fused-k."
    )
    parser.add_argument("--vector-k", type=int, default=15)
    parser.add_argument("--bm25-k", type=int, default=15)
    parser.add_argument("--fused-k", type=int, default=20)
    parser.add_argument("--context-k", type=int, default=5)
    parser.add_argument(
        "--previous-query",
        action="append",
        default=[],
        help="Prior user question. Repeat in order.",
    )


def settings(args):
    check_limits(args.vector_k, args.bm25_k)
    check_limits(args.fused_k, args.context_k)
    if args.top_k is not None:
        check_limits(args.top_k, args.context_k)
    return {
        k: getattr(args, k) for k in ("mode", "top_k", "context_k", "vector_k", "bm25_k", "fused_k")
    }
