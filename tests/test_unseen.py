"""New phrasing regression tests. Real search, synthetic evidence selections only."""

from pathlib import Path
from unittest.mock import Mock
import json
import pytest
from streamlit.testing.v1 import AppTest

from generation import client
from generation.pipeline import generate
from generation.validation import _eligible
from generation.prompt import visible, project
from generation.errors import GenerationError
from retrieval.search import session
from retrieval.conversation import standalone
from support import service

CASES = [
    [2, 0, "Does an intermediary get a cut when I invest in direct funds?"],
    [3, 0, "I sold my mutual fund units today. When will the money land?"],
    [4, 0, "Who looks after the bullion backing my gold?"],
    [5, 0, "Can they ship a real coin to my house if I cash out my digital gold?"],
    [89, 0, "A shop billed me twice. How do I challenge the second charge?"],
    [88, 0, "Is there a limit on the number of outgoing UPI transfers?"],
    [127, 1, "How much does UPI cost when I pay a shopkeeper?"],
    [167, 1, "If I use Metal to book a flight what do I earn?"],
    [169, 2, "I have a medical emergency, can my card ceiling go up just for now?"],
    [170, 2, "Do I still get an interest free period if I only paid the minimum last month?"],
    [166, 2, "Do I get airport entry with Luxe every three months?"],
    [291, 2, "Can I set up a savings account without visiting a branch?"],
    [291, 3, "Will a virtual card arrive as soon as I join?"],
    [292, 0, "With full KYC is there a ceiling on my RTGS transfers?"],
    [355, 2, "If the 5th falls on a bank holiday when do you collect my instalment?"],
    [355, 1, "Which methods can I use to repay my personal loan automatically?"],
    [353, 4, "Do write offs affect my eligibility for the personal loan?"],
    [352, 2, "What is the age requirement to qualify for a personal loan?"],
    [412, 4, "Is a webcam and mic necessary for video verification?"],
    [413, 2, "Can I get a dormant account working again by calling support?"],
    [412, 0, "Do video KYC staff work on Saturdays?"],
    [412, 2, "Will a photo of my PAN on my mobile work instead of the real one?"],
]


@pytest.fixture(scope="module")
def engine():
    with session() as search:
        yield search


def response(sid, position):
    return json.dumps(
        {
            "status": "answered",
            "claims": [dict(source_id=sid, excerpt="@" + str(position))],
            "unsupported_portions": [],
        }
    )


@pytest.mark.parametrize("row,atom,q", CASES)
def test_policy_paraphrase(engine, row, atom, q):
    # Labels are used only to probe retrieval and the acceptance of a
    # known-good selection. This is not a measurement of LLM correctness.
    result = engine.retrieve(q)
    target = visible(list(_eligible().values())[row]["source_evidence"][atom]["value"])

    def point(messages):
        for sid, src in json.loads(messages[-1]["content"])["evidence"].items():
            if target in src["statements"]:
                return response(sid, 1 + src["statements"].index(target))
        pytest.fail("Missing expected policy in prompt")

    answer = generate(result, complete=point)
    assert answer.status == "answered"
    assert target in [visible(c.excerpt) for c in answer.claims]
    for c in answer.claims:
        assert (
            answer.sources[c.citation - 1].chunk_id
            == result["context"]["sources"][c.source_id]["chunk_id"]
        )


def test_usage_is_not_a_definition():
    src = list(_eligible().values())[355]
    q = "What is EMI?"
    data = dict(query=q, context={"sources": {"S1": src}})
    answer = generate(data, complete=Mock(return_value=response("S1", 1)))
    assert answer.status == "partially_answered" and "EMIs" in answer.claims[0].text
    data["query"] = "What does EMI stand for?"
    provider = Mock()
    assert generate(data, complete=provider).status == "insufficient_evidence"
    provider.assert_not_called()


def test_unsafe_neighbor_or_corrupted_record():
    rows = list(_eligible().values())
    data = dict(
        query="Do Video KYC agents work Saturdays?",
        context={"sources": {"S1": rows[418], "S2": rows[412]}},
    )
    provider = Mock(return_value=response("S2", 1))
    out = generate(data, complete=provider)
    assert out.status == "answered" and out.sources[0].source_id == "S2"
    assert "S1" not in json.loads(provider.call_args.args[0][-1]["content"])["evidence"]
    data["context"]["sources"]["S1"] = dict(rows[418], chunk_id="forged")
    provider.reset_mock()
    assert generate(data, complete=provider).status == "insufficient_evidence"
    provider.assert_not_called()


def test_short_followup_and_switch(engine):
    previous = ["I am applying for a personal loan"]
    assert "personal loan" in standalone("Any fees?", previous, engine.encoder.budget)
    assert standalone("What about Metal?", previous, engine.encoder.budget) == "What about Metal?"


def test_app_real_search_new_question(monkeypatch):
    monkeypatch.setattr(client, "credentials", lambda: None)
    monkeypatch.setattr(service, "settings", lambda: None)

    def choose(messages):
        request = json.loads(messages[-1]["content"])
        for sid, p in request["evidence"].items():
            for i, s in enumerate(p["statements"], 1):
                if "incorrect merchant debits" in s:
                    return response(sid, i)
        pytest.fail("Missing dispute evidence")

    monkeypatch.setattr(client, "complete", choose)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=180
    ).run()
    try:
        app.chat_input[0].set_value(
            "A shop billed me twice. How do I challenge the second charge?"
        ).run()
        assert not app.exception and not app.warning
        answer = app.session_state["turns"][-1]["answer"]
        assert "Report Issue" in answer.claims[0].text
        assert "Hybrid search" in answer.search_summary
        assert any("sources reviewed" in c.value for c in app.caption)
        assert len(app.expander) >= 1
    finally:
        service.engine.clear()
