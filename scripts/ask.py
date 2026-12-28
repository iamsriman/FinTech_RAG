"""Ask one grounded question. External processing requires explicit opt-in in .env."""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retrieval.cli import Parser, options, settings
from generation.errors import GenerationError
from generation.pipeline import ask, display


def main():
    parser = Parser(description=__doc__)
    parser.add_argument("--query", required=True)
    parser.add_argument("--json", action="store_true", help="Write structured JSON to stdout")
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Log safe OpenRouter response statistics to stderr",
    )
    options(parser)
    args = parser.parse_args()
    if args.diagnostics:
        logger = logging.getLogger("generation.client")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            logger.addHandler(logging.StreamHandler(sys.stderr))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        config = settings(args)
        answer = ask(args.query, previous=args.previous_query, **config)
    except ValueError:
        parser.error("Invalid candidate limits")
    except GenerationError as error:
        if args.json:
            print(json.dumps({"error": {"code": error.code, "message": str(error)}}))
        else:
            print(f"Generation failed: {error}", file=sys.stderr)
        return 1
    print(answer.model_dump_json(indent=2) if args.json else display(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
