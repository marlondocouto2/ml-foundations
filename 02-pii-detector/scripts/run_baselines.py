"""Stage 1: build the sentence data and score three baselines on the test set.

    python scripts/run_baselines.py

Writes reports/results.json (all numbers) and reports/examples.json (sentences for error analysis).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evaluate as ev  # noqa: E402
import pii_data  # noqa: E402
import regex_rules  # noqa: E402

TARGET_RECALL = 0.99      # the gatekeeper should let at most 1 PII sentence in 100 through
EXTRA_TARGETS = [0.90, 0.95, 0.98]
SEED = 0


def tfidf_models():
    return {
        # Words: "account", "password", "Dear" ... each word is a feature.
        "tfidf_words": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LogisticRegression(max_iter=2000, C=4.0, random_state=SEED)),
        # Characters: 2-5 letter chunks inside each word, so "@gm", "0x1f" or "4-55" become
        # features and the model can learn the *shape* of a value, not only the words around it.
        "tfidf_chars": make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, lowercase=False,
                            sublinear_tf=True, max_features=300_000),
            LogisticRegression(max_iter=2000, C=4.0, random_state=SEED)),
    }


def describe(name, y, flag, types, extra=None) -> dict:
    out = {"model": name, **ev.summary(y, flag),
           "by_family": ev.recall_by_family(types, flag),
           "by_type": ev.recall_by_type(types, flag)}
    out.update(extra or {})
    return out


def main():
    t0 = time.time()
    df = pii_data.make_sentences(pii_data.load_english_messages())
    train, val, test = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    data = {s: {"messages": int(d.message_id.nunique()), "sentences": len(d),
                "pii_share": round(float(d.has_pii.mean()), 4)}
            for s, d in (("train", train), ("val", val), ("test", test))}
    print(f"Sentences: {data}  ({time.time() - t0:.0f}s)")

    y_test, types_test = test.has_pii.to_numpy(), test.types.tolist()
    results = []

    # 0. Flag everything: perfect recall, useless. Every model must beat its false-alarm rate (100%).
    results.append(describe("flag_everything", y_test, np.ones(len(test), bool), types_test))

    # 1. Regex rules (nothing to train).
    rule_hits = [regex_rules.matches(t) for t in test.text]
    flag = np.array([bool(h) for h in rule_hits])
    per_rule = {}
    for rule in regex_rules.RULES:
        fired = np.array([rule in h for h in rule_hits])
        per_rule[rule] = {"fires_on_pii": int((fired & y_test).sum()),
                          "fires_on_clean": int((fired & ~y_test).sum())}
    results.append(describe("regex", y_test, flag, types_test, {"per_rule": per_rule}))
    regex_flag = flag

    # 2-3. TF-IDF + logistic regression: fit on train, pick the threshold on val, score test once.
    scores = {}
    for name, model in tfidf_models().items():
        model.fit(train.text, train.has_pii)
        val_scores = model.predict_proba(val.text)[:, 1]
        test_scores = model.predict_proba(test.text)[:, 1]
        scores[name] = test_scores
        thr = ev.threshold_for_recall(val.has_pii, val_scores, TARGET_RECALL)
        curve = []
        for target in EXTRA_TARGETS + [TARGET_RECALL]:
            t = ev.threshold_for_recall(val.has_pii, val_scores, target)
            s = ev.summary(y_test, test_scores >= t)
            curve.append({"target_recall": target, "threshold": t,
                          "test_recall": s["recall"], "test_false_alarm_rate": s["false_alarm_rate"]})
        results.append(describe(name, y_test, test_scores >= thr, types_test, {
            "threshold": thr,
            "average_precision": float(average_precision_score(y_test, test_scores)),
            "recall_curve": curve,
            "features": len(model[0].vocabulary_),
        }))
        print(f"{name}: fitted ({time.time() - t0:.0f}s)")

    best = min((r for r in results if r["model"].startswith("tfidf")), key=lambda r: r["false_alarm_rate"])
    best_flag = scores[best["model"]] >= best["threshold"]

    report = {"dataset": pii_data.DATASET, "language": "en", "target_recall": TARGET_RECALL,
              "data": data, "results": results}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "results.json").write_text(json.dumps(report, indent=2))

    def pick(mask, n=15):
        rows = test[mask].head(n)
        return [{"text": t, "types": ty} for t, ty in zip(rows.text, rows.types)]

    examples = {
        "regex_missed": pick(y_test & ~regex_flag),
        "regex_false_alarms": pick(~y_test & regex_flag),
        f"{best['model']}_missed": pick(y_test & ~best_flag),
        f"{best['model']}_false_alarms": pick(~y_test & best_flag),
    }
    (ROOT / "reports" / "examples.json").write_text(json.dumps(examples, indent=2))

    print(f"\n{'model':<16}{'recall':>8}{'false alarms':>14}{'precision':>11}")
    for r in results:
        print(f"{r['model']:<16}{r['recall']:>8.1%}{r['false_alarm_rate']:>14.1%}{r['precision']:>11.1%}")
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
