"""Opt-in, end-to-end Streamlit checks. No fixtures, cached answers or model substitutions."""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import httpx2
from streamlit.testing.v1 import AppTest
from generation import client
from generation.errors import GenerationError
from generation.validation import PERSONAL, PRIVATE, INJECTION
from scripts.openrouter_quota import counter

# Entire outbound message pairs, including system instructions. These exact
# customer-facing prompts were reviewed offline before the first live run.
# An index, ranking or prompt change needs a fresh privacy review.
REVIEWED = """9508f1e1d2280fceed3945d8490893c0cf732040e1ffb20b898084973288b5fa cbeb00e87061b0ebf4a13d0fa510a62da700b93926e23116a2fe5f62b16d3f45
3b40b7d889a4268bafe1595bce439ce94c2be51a423480fabb4ebbb1d3fecf94 f905ec2a447626ec4e89aa20ff634dc1120b0e136987da64ef2b7239bc3ae23e
5c14d36bd633e61fdc10ce805e5fc7b504807be7e9a2e2de30e91c0dd6a02644 ce835202b0653db08f4af776dc8f3bb96bd8bab5df6a3d1fac78a05682c8a34a
b6239cd2928d5fb88dc6c73e44a0e94042bbd5489849aad9780e22b68a3a4e99 1f522c43565aa0883cc58f0f152c38e11ed1179f0a063b093df3cb4764507439
e6a1fb8be54ec26be4be3488b4d894dc360691a801127b40b434772e52db51c2 93645586b8c27bd2763edb4f05b25c0a5e0ad5c496ddf854825bd939a690abda
19ee6ec7d40fcc81628bcd04ef21d7c754c9dc1a1045aa6f12be1ca8b2c789a7 60424e2389a53078ebe09374b5475f89d8952888ccda8740f5660c7f13f22ca2""".splitlines()
QUESTIONS = [
    "I redeemed my mutual fund units. Which account will the proceeds go to and how long could it take?",
    "If I scan a shop's QR code and pay by UPI, does FinBase take a fee from me?",
    "How does Luxe cashback compare between an online order and swiping my card in a store?",
    "Do I need to keep money in my digital savings account to avoid maintenance charges?",
    "When my personal loan EMI date lands on a bank holiday, is the debit moved earlier or later?",
    "Why must I turn on location access for my video KYC appointment?",
]


def cooldown(recent, now):
    """Respect the app's rolling four-requests-per-minute window."""
    return max(0, recent[-4] + 61 - now) if len(recent) >= 4 else 0


def run(numbers):
    key = client.credentials()
    dest = ROOT / "storage/qa/realchat" / str(time.time_ns())
    dest.mkdir(parents=True)
    print(dest, flush=True)
    report = {"model": client.MODEL, "turns": [], "calls": []}

    def save():
        (dest / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")

    send = client.request

    def guarded(messages):
        # Never change the prompt, completion or model. Verify before every
        # real SDK request and record only safe envelope statistics.
        digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
        if (
            len(attempts) >= 2
            or digest != REVIEWED[n - 1].split()[len(attempts)]
            or any(p.search(messages[1]["content"]) for p in (PERSONAL, PRIVATE, INJECTION))
        ):
            raise GenerationError("sensitive")
        # Reserve one request for each remaining untested document.
        if len(report["calls"]) >= budget - (len(numbers) - numbers.index(n) - 1):
            raise GenerationError("rate_limit")
        attempts.append(digest)
        t = time.perf_counter()
        result, limit = send(messages, expected_key=key)
        u = result.usage
        if not re.fullmatch(r"gen-[a-zA-Z0-9_-]{5,100}", result.id):
            raise GenerationError("provider")
        record = dict(
            n=n,
            id=result.id,
            ms=round(1000 * (time.perf_counter() - t)),
            prompt=u.prompt_tokens,
            completion=u.completion_tokens,
            reasoning=getattr(u.completion_tokens_details, "reasoning_tokens", None),
            cost=getattr(u, "cost", None),
            finish=next(
                (
                    c.finish_reason
                    for c in result.choices
                    if c.finish_reason in client.FINISH_REASONS
                ),
                None,
            ),
        )
        report["calls"].append(record)
        save()
        return result, limit

    with httpx2.Client(
        headers={"Authorization": "Bearer " + key.get_secret_value(), "Cache-Control": "no-store"},
        follow_redirects=False,
        trust_env=False,
        timeout=20,
    ) as http:
        report["before"] = counter(http)
        print("free requests", report["before"], flush=True)
        budget = (
            min(2 * len(numbers), report["before"].get("remaining", 0))
            if isinstance(report["before"], dict)
            else 0
        )
        if budget < len(numbers):
            raise GenerationError("rate_limit")
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
        if app.exception or app.selectbox[0].value != "Hybrid":
            raise RuntimeError("App startup failure")
        client.request = guarded
        try:
            for n in numbers:
                if report["turns"]:
                    app.button(key="new_chat").click().run()
                    time.sleep(4)
                if app.session_state["turns"]:
                    raise RuntimeError("Unexpected history")
                recent = app.session_state["requests"]
                time.sleep(cooldown(recent, time.monotonic()))
                attempts = []
                start = time.perf_counter()
                app.chat_input[0].set_value(QUESTIONS[n - 1]).run()
                if app.exception or not app.session_state["turns"]:
                    raise RuntimeError("Streamlit turn failed")
                turn = app.session_state["turns"][-1]
                ans = turn.get("answer")
                outcome = ans.status if ans else turn.get("error", "unknown")
                if (
                    outcome == "rate_limit"
                    and len(attempts) == 1
                    and report["calls"]
                    and report["calls"][-1]["n"] == n
                ):
                    outcome = "retry_budget"
                row = dict(
                    n=n,
                    status=outcome,
                    ms=round(1000 * (time.perf_counter() - start)),
                    attempts=len(attempts),
                )
                if ans:
                    row["answer"] = ans.model_dump()
                    row["ui_refs"] = bool(ans.sources) and all(
                        any(
                            ref.document_title in x.label and f"[{ref.number}]" in x.label
                            for x in app.expander
                        )
                        and any(
                            ref.chunk_id in x.value
                            and "Section " + (ref.subsection_number or ref.section_number)
                            in x.value
                            for x in app.caption
                        )
                        for ref in ans.sources
                    )
                    row["ui_excerpts"] = bool(ans.claims) and all(
                        any(c.excerpt in x.value and f"Page {c.page}" in x.value for x in app.text)
                        for c in ans.claims
                    )
                report["turns"].append(row)
                save()
                print(
                    n,
                    outcome,
                    len(attempts),
                    row.get("ui_refs"),
                    row.get("ui_excerpts"),
                    flush=True,
                )
                if outcome in (
                    "sensitive",
                    "configuration",
                    "authentication",
                    "rate_limit",
                    "connection",
                    "unavailable",
                    "timeout",
                    "provider",
                ):
                    break
        finally:
            client.request = send
        time.sleep(4)
        for r in report["calls"]:
            for wait in (0, 4, 8):
                if wait:
                    time.sleep(wait)
                response = http.get(client.BASE + "/generation", params={"id": r["id"]})
                if response.status_code != 404:
                    break
            r["lookup_http"] = response.status_code
            if response.status_code == 200:
                data = response.json()["data"]
                r["verified"] = bool(
                    data.get("id") == r["id"]
                    and not data.get("response_cache_source_id")
                    and data.get("native_tokens_completion") == r["completion"]
                    and data.get("total_cost") == 0
                    and re.fullmatch(
                        r"nvidia/nemotron-3\.5-lightning(?:-\d{8})?:free", data.get("model", "")
                    )
                    and data.get("provider_name", "").lower() == "nvidia"
                )
            save()
        report["after"] = counter(http)
        print(
            "verified",
            sum(bool(r.get("verified")) for r in report["calls"]),
            report["after"],
            flush=True,
        )
        save()
        # UI success alone is insufficient. Fail the command if an API
        # lookup, source display or answer status requires investigation.
        if (
            len(report["turns"]) != len(numbers)
            or any(
                t["status"] != "answered"
                or not t.get("ui_refs")
                or not t.get("ui_excerpts")
                or not t["attempts"]
                for t in report["turns"]
            )
            or not all(c.get("verified") for c in report["calls"])
        ):
            raise SystemExit("Incomplete verification. Check the local report.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true", required=True)
    p.add_argument("--cases", type=int, nargs="+", choices=range(1, 7), default=range(1, 7))
    try:
        run(list(dict.fromkeys(p.parse_args().cases)))
    except GenerationError as exc:
        raise SystemExit(exc.code) from None
    except httpx2.HTTPError:
        raise SystemExit("Network error") from None
