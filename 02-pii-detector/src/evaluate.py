"""Metrics for a PII gatekeeper, where missing PII is the costly mistake.

- recall: share of sentences with PII that were flagged (1 - leak rate). The number we protect.
- false-alarm rate: share of clean sentences flagged anyway. The cost of being careful.
- precision: share of flags that were right. Shown for reference, but with 84% of sentences
  containing PII, even "flag everything" gets 84% precision, so it flatters weak models.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve

# The dataset's 56 PII types, grouped so the results read as "where it works and where it doesn't".
FAMILIES = {
    "Names": ["FIRSTNAME", "MIDDLENAME", "LASTNAME", "PREFIX", "USERNAME", "ACCOUNTNAME"],
    "Contact": ["EMAIL", "PHONENUMBER", "URL"],
    "Address and location": ["STREET", "BUILDINGNUMBER", "SECONDARYADDRESS", "CITY", "COUNTY", "STATE",
                             "ZIPCODE", "NEARBYGPSCOORDINATE", "ORDINALDIRECTION"],
    "Money and accounts": ["CREDITCARDNUMBER", "CREDITCARDCVV", "CREDITCARDISSUER", "MASKEDNUMBER", "IBAN",
                           "BIC", "ACCOUNTNUMBER", "PIN", "AMOUNT", "CURRENCY", "CURRENCYSYMBOL",
                           "CURRENCYCODE", "CURRENCYNAME", "BITCOINADDRESS", "ETHEREUMADDRESS",
                           "LITECOINADDRESS"],
    "Government IDs": ["SSN", "VEHICLEVIN", "VEHICLEVRM"],
    "Online and devices": ["IPV4", "IPV6", "IP", "MAC", "USERAGENT", "PASSWORD", "PHONEIMEI"],
    "Dates and times": ["DATE", "DOB", "TIME", "AGE"],
    "Personal traits": ["SEX", "GENDER", "EYECOLOR", "HEIGHT"],
    "Work": ["JOBTITLE", "JOBAREA", "JOBTYPE", "COMPANYNAME"],
}
FAMILY_OF = {t: fam for fam, types in FAMILIES.items() for t in types}


def summary(y_true, y_flag) -> dict:
    y_true, y_flag = np.asarray(y_true, bool), np.asarray(y_flag, bool)
    tp = int((y_true & y_flag).sum())
    fn = int((y_true & ~y_flag).sum())
    fp = int((~y_true & y_flag).sum())
    tn = int((~y_true & ~y_flag).sum())
    return {
        "recall": tp / max(tp + fn, 1),
        "false_alarm_rate": fp / max(fp + tn, 1),
        "precision": tp / max(tp + fp, 1),
        "missed_pii_sentences": fn,
        "false_alarms": fp,
        "pii_sentences": tp + fn,
        "clean_sentences": fp + tn,
    }


def recall_by_type(types_per_row, y_flag) -> dict[str, dict]:
    """For each PII type: of the sentences that contain it, how many were flagged."""
    seen, caught = {}, {}
    for types, flag in zip(types_per_row, y_flag):
        for t in types:
            seen[t] = seen.get(t, 0) + 1
            caught[t] = caught.get(t, 0) + int(bool(flag))
    return {t: {"n": seen[t], "recall": caught[t] / seen[t]} for t in sorted(seen)}


def recall_by_family(types_per_row, y_flag) -> dict[str, dict]:
    """Same, by family: a sentence counts for a family if it contains any type from it."""
    seen, caught = {}, {}
    for types, flag in zip(types_per_row, y_flag):
        for fam in {FAMILY_OF.get(t, "Other") for t in types}:
            seen[fam] = seen.get(fam, 0) + 1
            caught[fam] = caught.get(fam, 0) + int(bool(flag))
    return {f: {"n": seen[f], "recall": caught[f] / seen[f]} for f in FAMILIES if f in seen}


def threshold_for_recall(y_true, scores, target: float) -> float:
    """Highest score threshold that still catches at least `target` of the PII sentences.

    Higher thresholds mean fewer false alarms, so we take the highest one that meets the recall
    we need. It is chosen on the validation set and then frozen for the test set.
    """
    _, recall, thresholds = precision_recall_curve(y_true, scores)
    ok = np.where(recall[:-1] >= target)[0]       # recall[i] goes with thresholds[i]
    return float(thresholds[ok[-1]])
