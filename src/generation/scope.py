"""Request dimensions and source-bound acronym checks for the reviewed snapshot."""

import re

from retrieval.understanding import corrected, definition, NAMES


def withheld(question):
    q = corrected(question).lower()
    if re.search(r"\b(?:non[- ]?partner|other bank|out.of.network)\b", q) and "atm" in q:
        return "The non-partner ATM terms cannot be verified."
    if re.search(r"\bupi\b", q) and re.search(
        r"\b(?:amount|value|money|how much|limit|cap|maximum)\b", q
    ):
        frequency = re.search(r"\b(?:how many|number of|frequency|count)\b", q)
        if not frequency and not re.search(r"\b(?:fee|cost|charge|commission|pricing)s?\b", q):
            return "The UPI amount limit has an unreadable currency symbol. A payment count cannot verify an amount."
    if re.search(r"\b(?:fd|fixed deposits?)\b", q) and (
        re.search(r"\b(?:amount|money|principal|how much)\b", q)
        and re.search(r"\b(?:deposit|invest|put|minimum|maximum|single|at most|limit)\b", q)
        and not re.search(r"penalty|interest|tax|tds", q)
        or re.search(r"\b(?:min|max)(?:imum)? (?:fixed deposit|fd) (?:size|limit|amount)\b", q)
    ):
        return "The deposit amount cannot be verified because its currency symbol is unreadable."
    if re.search(
        r"\b(?:underwriting manager|risk level|exception criteria|deviation approval)\b", q
    ):
        return "Exception approval levels differ across operational FAQ cases and cannot be verified as a general policy."
    if re.search(r"\b(?:rd|recurring deposits?)\b", q):
        return "There is no verified recurring deposit policy in these sources."
    if re.fullmatch(
        r"(?:what(?:'s| is) )?(?:the )?(?:fee|charge|limit|rate|maximum|minimum)[?!. ]*", q
    ) or re.fullmatch(r"how much is the (?:fee|charge|limit)[?!. ]*", q):
        return "Please specify the product and transaction."
    return None


def limited_scope(question, claims):
    if any(re.search(r"\(partner\)", c.text, re.I) for c in claims) and not re.search(
        r"\bpartner\b", question, re.I
    ):
        return "the allowance at non-partner ATMs"
    return None


def expansion(question, source, excerpt):
    """Only display a spelling-out attested in a single product passage."""
    key = definition(question)
    if not key:
        return None
    full = NAMES[key]
    match = re.search(rf"\b{re.escape(full)}\b", excerpt, re.I)
    # Search aliases (e.g. CIBIL to credit bureau score) are not definitions.
    if not match or "".join(w[0] for w in full.split()) != key:
        return None
    pages = {a["page"] for a in source["source_evidence"] if a["value"] == excerpt}
    if not any(
        re.search(rf"\b{key.upper()}\b", str(a["value"]))
        for a in source["source_evidence"]
        if a["page"] in pages
    ):
        return None
    return f"{key.upper()} — {match[0]}"


def matches_field(question, statement):
    """Necessary checks for common field confusions, not a proof of entailment."""
    q = question.casefold()
    for request, needed in [
        (r"\b(?:citizenship|nationality|citizen)\b", r"\bcitizen|nationality"),
        (r"\b(?:initial|new|starting) credit limits?\b", r"initial|starting|origination"),
        (r"\b(?:open|opening|set up)\b.{0,35}\bsavings?\b", r"open|onboard"),
        (
            r"\b(?:billed|debited|charged) twice\b|\bduplicate (?:payment|charge|debit)\b",
            r"double|twice|duplicate",
        ),
        (r"\bwrite[ -]?offs?\b", r"write[ -]?off"),
        (
            r"\b(?:low|zero) (?:savings? )?balance\b.{0,30}(?:fee|charge|penalty)|(?:fee|charge|penalty).{0,45}\b(?:low|zero) (?:savings? )?balance",
            r"fee|charge|penalty",
        ),
        (r"\batms?\b.{0,40}\bwithdraw|\bwithdraw\w*\b.{0,40}\batms?\b", r"withdraw"),
        (r"\bminimum age\b|\bhow old\b.{0,30}\bminimum\b", r"minimum|at least"),
        (r"\bmaximum age\b", r"maximum|at most"),
        (r"\bpartner atms?\b", r"\bpartner\b"),
        (r"\bfree\b.{0,65}\batms?\b", r"free|complimentary"),
        (r"\bfoir\b", r"\bfoir\b|obligation to income"),
        (
            r"(?:minimum|maximum) (?:bureau |credit )?score",
            r"(?:bureau|credit|cibil).{0,50}score|score.{0,55}(?:cibil|experian)",
        ),
        (r"\b(?:minimum age|how old|age limit)\b", r"\bage\b|\byears? (?:old|completed)"),
        (r"\b(?:how many|number of)\b.{0,40}\bupi\b", r"\b(?:payments|transactions|frequency)\b"),
        (r"\bfree\b.{0,20}\batms?\b|\batms?\b.{0,30}\bfree\b", r"free|complimentary"),
        (r"\b(?:provisional credit|provisional merchant)\b", r"provisional"),
        (r"\b(?:photocopy|photocopies|scanned)\b", r"photocop|scan|original"),
    ]:
        if re.search(request, q) and not re.search(needed, statement, re.I | re.S):
            return False
    return True
