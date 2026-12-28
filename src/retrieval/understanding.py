"""Conservative search cues. Never use expansions as source evidence."""

import re
from functools import lru_cache

from .ranking import tokens

NAMES = {
    "fd": "fixed deposit",
    "rd": "recurring deposit",
    "upi": "unified payments interface",
    "kyc": "know your customer",
    "atm": "automated teller machine",
    "emi": "equated monthly installment",
    "cibil": "credit bureau score",
    "tds": "tax deducted at source",
    "apr": "annual percentage rate",
    "p2p": "peer to peer",
    "ovd": "officially valid document",
}
SPELLING = {
    "deposite": "deposit",
    "depoist": "deposit",
    "depsoit": "deposit",
    "fixd": "fixed",
    "depost": "deposit",
    "withdrawls": "withdrawals",
    "withdrawl": "withdrawal",
    "paymnt": "payment",
    "paymnts": "payments",
    "transction": "transaction",
    "transcation": "transaction",
    "tranaction": "transaction",
    "minumum": "minimum",
    "minimun": "minimum",
    "maximun": "maximum",
    "credt": "credit",
    "crdit": "credit",
    "accout": "account",
    "documnts": "documents",
    "docments": "documents",
    "intrest": "interest",
    "tenur": "tenure",
    "balence": "balance",
    "elgibility": "eligibility",
    "lon": "loan",
    "cibilscore": "CIBIL score",
    "intrested": "interested",
}
SYNONYMS = {
    "billed": "debit",
    "deducted": "debit",
    "deduction": "debit",
    "twice": "double",
    "duplicate": "double",
    "duplicated": "double",
    "shop": "merchant",
    "store": "merchant",
    "shopkeeper": "merchant",
    "vendor": "merchant",
    "challenge": "dispute",
    "contest": "dispute",
    "disputed": "dispute",
    "auto": "automated",
    "automatically": "automated",
    "automatic": "automated",
    "repay": "repayment",
    "repaying": "repayment",
    "instalment": "emi",
    "installment": "emi",
    "outgoing": "outbound",
    "ceiling": "limit",
    "maximum": "maximum",
    "redeem": "redemption",
    "redeemed": "redemption",
    "reimburse": "refund",
    "ship": "delivery",
    "delivered": "delivery",
    "shipping": "delivery",
    "webcam": "camera",
    "mic": "microphone",
    "photo": "photocopy",
    "telephone": "phone",
    "calling": "phone",
    "hotline": "helpline",
    "intermediary": "distributor",
    "broker": "distributor",
    "earning": "reward",
    "earn": "reward",
    "earnings": "reward",
    "qualifying": "eligible",
    "eligibility": "eligible",
    "break": "close",
    "premature": "early",
    "liquidate": "close",
    "closure": "close",
    "cancelled": "cancel",
    "reverse": "cancel",
    "undo": "cancel",
    "charged": "fee",
    "cost": "fee",
    "charge": "fee",
    "complimentary": "free",
    "lowest": "minimum",
    "highest": "maximum",
    "least": "minimum",
    "cap": "limit",
    "capped": "limit",
    "criteria": "eligibility",
    "qualify": "eligible",
    "freeze": "lock",
    "unfreeze": "unlock",
    "docs": "document",
    "paperwork": "document",
    "monthly": "month",
    "daily": "day",
    "annually": "annual",
    "debiting": "debit",
    "debited": "debit",
    "transfer": "payment",
    "transaction": "payment",
    "citizenship": "citizen",
    "nationality": "citizen",
    "reactivated": "reactivate",
    "applies": "applicable",
    "digitally": "digital",
    "opening": "open",
    "penalty": "fee",
    "needed": "required",
    "require": "required",
    "need": "required",
    "availability": "available",
}
FILLER = set(
    "a an the bank finbase i me for of to can what which is am are does my how in if should from do when how please you tell about much many on it and be with by there any under per who at as has have or your show where will would could their these this that customer account policy".split()
)
DEFINITION = re.compile(
    r"^(?:please\s+)?(?:what(?:'s| is| are)|define|explain|meaning of|what does)\s+(?:an? |the )?([a-z]{2,7})(?:\s+(?:mean|stand for))?[\s?.!]*$",
    re.I,
)
ORDINAL = re.compile(r"\s*\([^()]*\b(?:case|query|inquiry) \d+\)\s*$", re.I)
CODE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z]+)*-\d+\b", re.I)


def corrected(q):
    # Do not modify identifiers, account data, quantities or punctuation.
    return re.sub(r"(?<![\w-])[a-zA-Z]+(?![\w-])", lambda m: SPELLING.get(m[0].lower(), m[0]), q)


def expanded(q):
    words = set(tokens(q))
    extras = [v for k, v in NAMES.items() if k in words and v not in q.lower()]
    for k, v in NAMES.items():
        if v in q.lower() and k not in words:
            extras.append(k.upper())
    extras.extend(sorted(cues(q) - words))
    return " ".join([q, *extras])


def facets(q):
    # A printed case identifier following a question mark belongs to the same FAQ.
    if ORDINAL.search(q):
        return [q]
    parts = re.split(
        r"\?\s+|\s+(?:and|also)\s+(?=(?:what|who|where|how|when|can|which|is|are|does|do|why)\b)",
        q,
        flags=re.I,
    )
    return [s.strip() for s in parts if s.strip()][:3]


def definition(q):
    match = DEFINITION.fullmatch(q.strip())
    return match[1].lower() if match and match[1].lower() in NAMES else None


# Normalize short phrases on both sides of a search. Never edit the
# underlying passage or infer a monetary value, date, rate or polarity.
PHRASES = (
    (r"\bset(?:ting)? up\b", "open"),
    (r"\bwrite[ -]?offs?\b", "writeoff"),
    (r"\b(?:sign up|enrol|register)\b", "open"),
    (r"\b(?:due date|collection date)\b", "debit date"),
    (r"\bcredit rating\b", "credit score"),
    (r"\bcash (?:out|in)\b", "redemption"),
    (r"\b(?:cash machine|cashpoint)\b", "atm"),
    (r"\b(?:term|time) deposit\b", "fixed deposit"),
    (r"\b(?:without visiting a branch|from home)\b", "digital"),
)


def cues(text):
    text = text.casefold()
    for pattern, replacement in PHRASES:
        text = re.sub(pattern, replacement, text)

    def stem(w):
        if w in SYNONYMS:
            return SYNONYMS[w]
        if w.endswith("ies") and len(w) > 5:
            w = w[:-3] + "y"
        elif len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
        return SYNONYMS.get(w, w)

    return {stem(w) for w in tokens(text) if w not in FILLER}


@lru_cache(maxsize=1024)
def features(primary, detail):
    return cues(primary), cues(detail)


def content(row):
    m = row["metadata"]
    a = row["source_evidence"]
    if m["content_type"] == "faq":
        return ORDINAL.sub("", a[0]["value"]), a[1]["value"].split(" [Reference ")[0]
    if m["content_type"] == "table":
        return " ".join(" ".join(x["value"]) for x in a if x["type"] == "row"), ""
    return " ".join(x["value"] for x in a), m.get("subsection_heading") or ""


def relevance(question, row):
    primary, detail = content(row)
    words, secondary = features(primary, detail)
    keys = cues(question)
    if not keys:
        return 0.0
    matched = len(keys & words) + 0.65 * len((keys - words) & secondary)
    score = matched / len(keys)
    # Strong identifiers (e.g. rail names, form codes) matter more than
    # incidental overlap on generic product words.
    identifiers = keys & {
        "rtgs",
        "neft",
        "imps",
        "foir",
        "p2p",
        "p2m",
        "tds",
        "15g",
        "15h",
        "vapt",
        "pan",
        "concierge",
    }
    if identifiers:
        score += 0.50 * len(identifiers & (words | secondary)) / len(identifiers)
    if (
        definition(question)
        and NAMES[definition(question)] in primary.lower()
        and definition(question) in words
    ):
        score += 2
    codes = set(CODE.findall(question.lower()))
    if codes and codes.intersection(CODE.findall(primary.lower())):
        score += 2
    if row["metadata"]["content_type"] == "faq":
        if question.casefold() == row["source_evidence"][0]["value"].casefold():
            score += 5
        if ORDINAL.sub("", question).casefold().strip(" ?") == primary.casefold().strip(" ?"):
            score += 3
        elif len(keys & words) >= 2 and len(keys & words) / max(len(words), 1) >= 0.6:
            score += 0.2
    return score


def prioritize(q, ranked, anchors=()):
    """Prefer strong direct matches, then retain fusion order. Reserve slots for independent needs."""
    if not ranked:
        return []
    parts = facets(q)
    best = []
    for part in parts:
        matches = [(relevance(part, r), r) for r in ranked]
        high, hit = max(matches, key=lambda x: x[0])
        if high >= 0.60 and hit not in best:
            best.append(hit)
    # Preserve the strongest independent body match when title repetition
    # or a long FAQ appendix pushed a relevant policy below the context cut.
    for cid in anchors:
        match = next((r for r in ranked if r["chunk_id"] == cid), None)
        if match and match not in best:
            best.append(match)
    rest = [r for r in ranked if r not in best]
    for rank, r in enumerate(best + rest, 1):
        r["rank"] = rank
    return best + rest
