"""Baseline 1: hand-written rules, the way most companies start.

Each rule looks for the *shape* of a PII value: an @ and a dot for an email, 16 digits for a card.
Rules are precise for values with a fixed shape and blind to values that are just ordinary words
(names, cities, job titles). The results show exactly where that line falls.
"""
from __future__ import annotations

import re

_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"

RULES: dict[str, re.Pattern] = {
    # Contact
    "email": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    "url": re.compile(r"\bhttps?://\S+|\bwww\.\S+", re.I),
    "phone": re.compile(r"(?<![\w.])\+?\(?\d{1,4}\)?(?:[ .-]?\(?\d{2,5}\)?){2,5}(?![\w.])"),
    # Money and accounts
    "card_or_long_number": re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]){10,30}\b"),
    "bic": re.compile(r"\b[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b"),
    "crypto_address": re.compile(r"\b(?:0x[a-fA-F0-9]{40}|[13LM][a-km-zA-HJ-NP-Z1-9]{25,34}|bc1[a-z0-9]{25,62})\b"),
    "amount": re.compile(r"[$€£¥₹]\s?\d|\b\d[\d,.]*\s?(?:USD|EUR|GBP|dollars|euros|pounds)\b", re.I),
    # Government and personal IDs
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "number_5plus": re.compile(r"\b\d{5,}\b"),
    # Online and devices
    "ip_v4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "ip_v6_or_mac": re.compile(r"\b(?:[0-9a-fA-F]{1,4}[:-]){2,7}[0-9a-fA-F]{1,4}\b"),
    "user_agent": re.compile(r"\bMozilla/\d"),
    "random_token": re.compile(r"\b(?=\w*\d)(?=\w*[a-z])(?=\w*[A-Z])\w{8,}\b"),   # passwords, VINs, keys
    # Dates and times
    "date": re.compile(
        rf"\b\d{{1,4}}[/.-]\d{{1,2}}[/.-]\d{{1,4}}\b|\b{_MONTH}\s\d{{1,2}}(?:st|nd|rd|th)?,?\s\d{{4}}\b"
        rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s{_MONTH}\s\d{{4}}\b", re.I),
    "time": re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s?(?:[AaPp]\.?[Mm]\.?)?(?!\d)"),
    # Location
    "gps": re.compile(r"-?\d{1,3}\.\d{3,},\s?-?\d{1,3}\.\d{3,}"),
    # Names: the only cheap signal is a title in front of a capitalised word
    "title_before_name": re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Mx|Dr|Prof)\.?\s+[A-Z][a-z]+"),
}


def _phone_ok(match: str) -> bool:
    digits = sum(c.isdigit() for c in match)
    return 7 <= digits <= 15


def matches(text: str) -> list[str]:
    """Names of the rules that fire on this text."""
    hits = []
    for name, pattern in RULES.items():
        found = pattern.findall(text) if name != "phone" else [m.group() for m in pattern.finditer(text)]
        if name == "phone":
            found = [m for m in found if _phone_ok(m)]
        if found:
            hits.append(name)
    return hits


def contains_pii(text: str) -> bool:
    return bool(matches(text))
