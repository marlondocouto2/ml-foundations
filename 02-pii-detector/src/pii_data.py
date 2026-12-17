"""Turn the ai4privacy messages into labelled sentences, split by message.

Every message in the dataset contains PII, so a "does this contain PII?" model trained on whole
messages would learn to always say yes. Splitting messages into sentences gives natural "no PII"
examples written in the same style, so the model can't cheat by spotting a different source.
"""
from __future__ import annotations

import hashlib
import re

import pandas as pd

DATASET = "ai4privacy/pii-masking-200k"

# A sentence ends at . ! or ? (plus any closing quote or bracket) followed by whitespace, or at a line break.
# Requiring whitespace after the dot keeps emails, URLs and IPs ("john.doe@mail.com") in one piece.
_BOUNDARY = re.compile(r"[.!?]+[\"')\]]*\s+|\n+")
MIN_WORDS = 3   # shorter pieces ("Mr." or "Hi!") are merged into the next sentence


def load_english_messages() -> list[dict]:
    """Download (once, then cached by 🤗 Datasets) and keep the English messages."""
    from datasets import load_dataset

    ds = load_dataset(DATASET, split="train").filter(lambda r: r["language"] == "en")
    return [
        {"id": str(r["id"]), "text": r["source_text"],
         "spans": [(p["start"], p["end"], p["label"]) for p in r["privacy_mask"]]}
        for r in ds
    ]


def split_sentences(text: str, spans=()) -> list[tuple[int, int]]:
    """Return (start, end) character offsets of each sentence. Never cuts through a PII span."""
    cuts = [0]
    for m in _BOUNDARY.finditer(text):
        if any(s < m.start() < e for s, e, *_ in spans):
            continue                      # the "." belongs to a PII value, e.g. "Apt. 259"
        cuts.append(m.end())
    cuts.append(len(text))

    pieces = []
    for a, b in zip(cuts, cuts[1:]):
        chunk = text[a:b]
        if not chunk.strip():
            continue
        a += len(chunk) - len(chunk.lstrip())
        b -= len(chunk) - len(chunk.rstrip())
        pieces.append([a, b])

    merged: list[list[int]] = []
    carry = None                          # a short piece waiting to be glued to the next one
    for a, b in pieces:
        if carry is not None:
            a, carry = carry, None
        if len(text[a:b].split()) < MIN_WORDS:
            carry = a
            continue
        merged.append([a, b])
    if carry is not None:                 # a short piece at the very end joins the previous sentence
        if merged:
            merged[-1][1] = pieces[-1][1]
        else:
            merged.append([carry, pieces[-1][1]])
    return [tuple(p) for p in merged]


def pii_types(start: int, end: int, spans) -> list[str]:
    """PII labels whose span overlaps [start, end)."""
    return sorted({label for s, e, label in spans if s < end and e > start})


def split_of(message_id: str) -> str:
    """Assign a whole message to train / validation / test (70 / 15 / 15).

    Hashing the id (rather than shuffling) keeps the split identical on every run and every
    machine, and keeps all sentences of one message on the same side, so the test set never
    contains a sentence whose neighbours the model has already seen.
    """
    bucket = int(hashlib.md5(message_id.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 70 else "val" if bucket < 85 else "test"


def make_sentences(messages: list[dict]) -> pd.DataFrame:
    rows = []
    for msg in messages:
        split = split_of(msg["id"])
        for s, e in split_sentences(msg["text"], msg["spans"]):
            types = pii_types(s, e, msg["spans"])
            rows.append({"message_id": msg["id"], "split": split, "text": msg["text"][s:e],
                         "has_pii": bool(types), "types": types})
    return pd.DataFrame(rows)
