"""Conservative review rules. No heuristics can promote quarantined evidence."""

import re
from collections import defaultdict

UNKNOWN = re.compile(r"[■�\x00]")
# These concern paraphrases of reviewed claims, not body destinations or citations.
# Link by subject, never by FAQ ordinal. Keep timing, tax and conditions together.
FAMILIES = {
    "foreclosure": r"foreclos|clos(?:e|ing) (?:my |a )?personal loan",
    "part_prepayment": r"part[ -]?prepay|part[ -]?payment charge",
    "waiver_period": r"(?:annual|membership).{0,45}fee.{0,100}waiv|fee waiver.{0,80}(?:year|spend)",
    "stamp_fees": r"stamp duty|mandate registration|e-sign fee",
}
# Additional review holds where the clean wording elides a material qualification.
# Kept explicit so they can be narrowed following source-owner review.
CAUTIONS = {
    "reversal_timing_scope": r"auto[ -]?reversal|failed upi debit|reversal takes|expiry of the t\+2",
    "tenure_boundary": r"1 to 2-year fd",
    "fee_scope": r"account closure fee|levy any account closure|removes all balance and transaction limits",
    "tax_qualification": r"foreign currency markup|foreign exchange markup",
    "tier_dependency": r"tenure options of|standard daily transaction limit|maximum limit per transaction",
}


def normalized(text):
    text = re.sub(r"\[reference .*", "", text.lower())
    text = re.sub(r"\([^()]*\b(?:case|query|inquiry) \d+\)\s*$", "", text)
    text = re.sub(r"^(?:rule|clause|protocol|standard|guideline) [\d.]+:\s*", "", text)
    return " ".join(re.sub(r"[■�₹$€£,]", "", text).split())


def propagate(groups, flags):
    """Link claims before packing. Equal questions and repeated answers share risk."""
    subjects = defaultdict(list)
    copies = defaultdict(list)
    questions = defaultdict(list)
    claims_by_id = []
    keys = []
    for group in groups:
        for unit in group.all_units():
            if UNKNOWN.search(unit.text()):
                unit.issues.add("unresolved_glyph")
        if group.kind == "faq":
            claims = [group.all_units()]
        else:
            claims = [[u] for u in group.units]
        for claim in claims:
            main = [u for u in claim if u.kind != "subheading"][:2]
            text = " ".join(u.text() for u in main).lower()
            if group.subsection:
                # Include the actual subsection in subject matching. A generic
                # follow-up can depend on a disputed rule named only in its heading.
                text += " " + group.context[0].text().lower()
            if group.kind == "table":
                title = group.section["heading"].lower()
                if "reversal" in title:
                    text += " " + title
            # Ignore changing case numbers and reference suffixes for matching
            # only. No normalized text is written as source evidence.
            claim_id = len(claims_by_id)
            claims_by_id.append([u for u in claim if u.kind != "subheading"])
            signatures = [normalized(u.value if u.kind != "row" else u.text()) for u in main]
            keys.append([k for k in signatures if k])
            for k in keys[-1]:
                copies[k].append(claim_id)
            if group.kind == "faq" and len(main) == 2:
                # Preserve numbers, currency signs and punctuation in this comparison.
                answer = re.sub(r"\[reference .*", "", main[1].value.lower()).strip()
                questions[signatures[0]].append((claim_id, answer))
            for family, pattern in FAMILIES.items():
                if re.search(pattern, text):
                    subjects[family].append(claim_id)
            for issue, pattern in CAUTIONS.items():
                if re.search(pattern, text):
                    for u in main:
                        u.issues.add(issue)

    for entries in questions.values():
        if len({answer for _, answer in entries}) > 1:
            for i, _ in entries:
                claims_by_id[i][0].issues.add("divergent_faq_answers")

    def link(indices, family=None):
        units = [u for idx in indices for u in claims_by_id[idx]]
        ids = {fid for u in units for fid in u.direct}
        if family:
            # Only activate a subject hold when anchored in a real Stage 1 finding.
            if not ids:
                return
            reasons = {r for fid in ids for r in flags[fid]["stage1_flag"]["reasons"]}
            reasons.add(f"related_{family}")
        else:
            ids.update(fid for u in units for fid in u.related)
            reasons = {r for u in units for r in u.issues}
        for u in units:
            u.related.update(ids - u.direct)
            u.issues.update(reasons)

    for name, indices in subjects.items():
        link(indices, name)

    # A shared question can link two answers, one of which is also repeated in
    # the body. Resolve the whole connected component regardless of input order.
    seen = set()
    for i in range(len(keys)):
        if i in seen:
            continue
        pending = [i]
        component = []
        while pending:
            j = pending.pop()
            if j in seen:
                continue
            seen.add(j)
            component.append(j)
            for key in keys[j]:
                pending.extend(copies.pop(key, []))
        if len(component) > 1:
            link(component)


def text_bundles(units):
    """Keep colon-led lists and qualifications attached to their governing rule."""
    bundles = []
    listing = False
    for u in units:
        text = u.value.strip()
        label = text.endswith(":")
        continuation = re.match(
            r"^(?:exceptions?:|except\b|unless\b|however\b|subject to\b|provided\b|only if\b|"
            r"this (?:rate|fee|limit|rule)\b|the grace period is applicable|"
            r"goods and services tax|exclusions:|compensation is calculated|"
            r"paying only the minimum|if (?:the |a )?(?:loan|reversal|part-prepayment))",
            text,
            re.I,
        )
        if bundles and ((listing and not label) or continuation):
            bundles[-1].append(u)
        else:
            bundles.append([u])
        if label:
            listing = True
        elif u.kind != "list_item" or u.value.startswith(
            ("Rule ", "Clause ", "Standard ", "Protocol ", "Guideline ")
        ):
            listing = False
    return bundles
