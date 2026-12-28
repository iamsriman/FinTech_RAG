"""Bounded, deterministic topic resolution. No previous answers, raw history or disk state."""

import re
from collections import deque

from .search import clean_query
from .understanding import corrected

TOPIC = re.compile(
    r"\b(?:(?:neo|luxe|metal)(?: credit)? card|virtual debit card|credit card|"
    r"(?:digital )?savings account|fixed deposits?|fd|rd|recurring deposits?|personal loans?|digital gold|"
    r"video kyc|kyc|upi(?: (?:transfer|payment)s?)?|mutual funds?|debit card|neo|luxe|metal|"
    r"atm|rtgs|neft|imps|emi|digital silver)\b",
    re.I,
)
FOLLOW = re.compile(
    r"\b(?:it|its|that|this|those|them|they)\b|^(?:and |what about |how about |when\?|why\?)"
    r"|^(?:(?:any|what|which|how much|what are the|are there any) )?(?:fees?|charges?|documents?|"
    r"limits?|eligibility|requirements?|penalt(?:y|ies)|interest rates?|timings?|rewards?|exceptions?)\s*[?!.]*$",
    re.I,
)


class Conversation:
    def __init__(self):
        self.topics = deque(maxlen=4)

    def rewrite(self, query, budget):
        text = clean_query(query, budget)
        named = list(dict.fromkeys(m.group().lower() for m in TOPIC.finditer(corrected(text))))
        topic = named[0] if len(named) == 1 else None
        if not named and FOLLOW.search(text) and self.topics and self.topics[-1]:
            topic = self.topics[-1]
            replaced = re.sub(
                r"\bit\b(?!\s+(?:possible|necessary|true|safe))",
                "the " + topic,
                text,
                flags=re.I,
                count=1,
            )
            text = clean_query(
                replaced if replaced != text else f"Regarding the {topic}, {text}", budget
            )
        self.topics.append(topic)
        return text

    def retrieve(self, search, query, **options):
        result = search.retrieve(self.rewrite(query, search.encoder.budget), **options)
        result["original_query"] = query
        return result


def standalone(query, previous, budget):
    history = Conversation()
    for turn in previous[-4:]:
        history.rewrite(turn, budget)
    return history.rewrite(query, budget)
