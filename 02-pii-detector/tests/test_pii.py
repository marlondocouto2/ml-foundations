import numpy as np
import pytest

import evaluate as ev
import pii_data
import regex_rules


# --- Sentence splitting -------------------------------------------------------------------

def _sentences(text, spans=()):
    return [text[a:b] for a, b in pii_data.split_sentences(text, spans)]


def test_splits_on_sentence_ends():
    assert _sentences("Please secure your account. Your code is ready now! Call us today?") == [
        "Please secure your account.", "Your code is ready now!", "Call us today?"]


def test_dots_inside_values_do_not_split():
    text = "Write to john.doe@mail.com about it. Server 10.0.0.1 is down for now."
    assert _sentences(text) == ["Write to john.doe@mail.com about it.", "Server 10.0.0.1 is down for now."]


def test_never_cuts_through_a_pii_span():
    text = "Ship it to Apt. 259 Main Street today. Thanks for your help."
    spans = [(11, 19, "SECONDARYADDRESS")]            # "Apt. 259"
    assert _sentences(text, spans)[0] == "Ship it to Apt. 259 Main Street today."


def test_short_pieces_join_the_next_sentence():
    assert _sentences("Hi! Your order has shipped today.") == ["Hi! Your order has shipped today."]
    assert _sentences("Your order has shipped today. Thanks!") == ["Your order has shipped today. Thanks!"]


def test_sentence_labels_come_from_overlapping_spans():
    msg = {"id": "m1", "text": "Dear Ana, welcome aboard. Please secure your account now.",
           "spans": [(5, 8, "FIRSTNAME")]}
    df = pii_data.make_sentences([msg])
    assert df.has_pii.tolist() == [True, False]
    assert df.types.tolist() == [["FIRSTNAME"], []]


# --- Split by message ---------------------------------------------------------------------

def test_split_is_stable_and_roughly_70_15_15():
    ids = [f"msg-{i}" for i in range(20_000)]
    splits = [pii_data.split_of(i) for i in ids]
    assert splits == [pii_data.split_of(i) for i in ids]
    shares = {s: splits.count(s) / len(ids) for s in ("train", "val", "test")}
    assert shares["train"] == pytest.approx(0.70, abs=0.02)
    assert shares["val"] == pytest.approx(0.15, abs=0.02)


def test_all_sentences_of_a_message_share_a_split():
    msgs = [{"id": f"m{i}", "text": "First sentence is here. Second one is here too. And a third one.",
             "spans": []} for i in range(200)]
    df = pii_data.make_sentences(msgs)
    assert (df.groupby("message_id").split.nunique() == 1).all()


# --- Regex rules --------------------------------------------------------------------------

@pytest.mark.parametrize("text, rule", [
    ("Email me at ana.silva@example.org please", "email"),
    ("Pay with 5890724654311332 today", "card_or_long_number"),
    ("Pay with 5890 7246 5431 1332 today", "card_or_long_number"),
    ("Transfer to JO30FXCH0053016004002590010078 now", "iban"),
    ("SSN on file is 479-13-8850", "ssn"),
    ("Login from 109.4.61.213 detected", "ip_v4"),
    ("Device edaf:fd8f:e1e8:cfec:8bab:1afd:6aad:550c", "ip_v6_or_mac"),
    ("Send to 0x1ff90b9ec7fa013d7fadc6ae33da9d9ed7baec0b", "crypto_address"),
    ("Call +004-57 515 8727 now", "phone"),
    ("Born on 29/12/1957 in town", "date"),
    ("Meeting at 10:18 PM sharp", "time"),
    ("Your new password is Y2rWliOhf8Ir", "random_token"),
    ("Please thank Dr. Morgan for us", "title_before_name"),
])
def test_rules_catch_their_shape(text, rule):
    assert rule in regex_rules.matches(text)


@pytest.mark.parametrize("text", [
    "Please secure your account.",
    "If you get one, it's not from us.",
    "We have 3 new updates for 2 teams.",
])
def test_rules_stay_quiet_on_clean_sentences(text):
    assert regex_rules.matches(text) == []


def test_names_without_a_title_are_invisible_to_rules():
    # The known blind spot: a name is just a word. This is what the ML models are for.
    assert not regex_rules.contains_pii("Please send the report to Jordan by Friday.")


# --- Metrics ------------------------------------------------------------------------------

def test_summary_counts():
    s = ev.summary([1, 1, 1, 0, 0], [1, 1, 0, 1, 0])
    assert s["recall"] == pytest.approx(2 / 3)
    assert s["false_alarm_rate"] == pytest.approx(1 / 2)
    assert s["precision"] == pytest.approx(2 / 3)
    assert (s["missed_pii_sentences"], s["false_alarms"]) == (1, 1)


def test_threshold_for_recall_is_the_highest_that_meets_the_target():
    y = np.array([1, 1, 1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.6, 0.1])
    thr = ev.threshold_for_recall(y, scores, 0.75)
    assert thr == pytest.approx(0.7)                     # catches 3 of 4 PII, 0 false alarms
    assert ev.summary(y, scores >= ev.threshold_for_recall(y, scores, 1.0))["recall"] == 1.0


def test_recall_by_family_counts_a_sentence_once_per_family():
    out = ev.recall_by_family([["FIRSTNAME", "LASTNAME"], ["EMAIL"]], [True, False])
    assert out["Names"] == {"n": 1, "recall": 1.0}
    assert out["Contact"] == {"n": 1, "recall": 0.0}


def test_every_dataset_type_has_a_family():
    assert len(ev.FAMILY_OF) == 56
