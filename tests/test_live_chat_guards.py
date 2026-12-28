"""Local safety and timing checks only. No replacement providers or model outputs."""

from scripts.check_live_chat import cooldown, QUESTIONS
from generation.validation import _eligible, checked_sources
from generation.prompt import messages


def test_cooldown_uses_elapsed_seconds():
    assert cooldown([90, 92, 94], 100) == 0
    assert cooldown([90, 92, 94, 96], 100) == 51
    assert cooldown([90, 92, 94, 96], 161) == 0
    assert cooldown([2, 90, 92, 94, 96], 100) == 51


def test_operational_neighbors_not_sent_with_customer_faq():
    rows = list(_eligible().values())
    source = {f"S{i}": rows[n] for i, n in enumerate((135, 126, 90, 152, 116), 1)}
    safe = checked_sources(QUESTIONS[1], source)
    assert set(safe) == {"S1", "S2", "S4"}
    assert "FB-PAY-MEC" not in messages(QUESTIONS[1], safe)[1]["content"]
    assert checked_sources(QUESTIONS[1], {"S3": source["S3"]}) == {}
