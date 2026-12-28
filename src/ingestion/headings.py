"""Compare printed contents and top-level headings with a separate PDF decoder."""

import re
from collections import defaultdict


def heading_audit(pdf, doc):
    actual = defaultdict(list)
    printed = defaultdict(list)
    for page in pdf:
        for line in page.get_text().splitlines():
            text = " ".join(line.split()).removeprefix("• ").strip()
            item = re.match(r"^\[Section ([\w-]+): .+\]\(", text)
            title = re.match(r"^Section ([\w-]+): .+", text)
            if item:
                printed[item[1]].append((page.number + 1, text))
            elif title:
                actual[title[1]].append((page.number + 1, text))

    parsed = defaultdict(list)
    for section in doc["sections"]:
        parsed[section["number"]].append((section["page"], section["heading"]))
    contents = defaultdict(list)
    for entry in doc["table_of_contents"][1:]:
        contents[entry["number"]].append((entry["page"], entry["text"]))

    results = []
    for number in dict.fromkeys([*printed, *actual, *parsed, *contents]):
        toc = printed[number]
        body = actual[number]
        if toc != contents[number] or body != parsed[number]:
            status = "extraction_disagreement"
        elif len(toc) > 1 or len(body) > 1:
            status = "ambiguous_number"
        elif not body:
            status = "source_toc_only"
        elif not toc:
            status = "source_body_only"
        elif toc[0][1].split("]")[0][1:] != body[0][1]:
            status = "source_title_difference"
        else:
            status = "match"
        verified = len(body) == 1 and body == parsed[number]
        results.append(
            {
                "number": number,
                "status": status,
                "toc_page": toc[0][0] if len(toc) == 1 else None,
                "toc_entry": toc[0][1] if len(toc) == 1 else None,
                "body_page": body[0][0] if verified else None,
                "body_heading": body[0][1] if verified else None,
            }
        )
    if any(r["status"] in ("extraction_disagreement", "ambiguous_number") for r in results):
        doc["warnings"].append("Check heading and contents identification against the PDF.")
    return results
