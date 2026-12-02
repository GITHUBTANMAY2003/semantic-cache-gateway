"""Tests for the threshold-study math: precision, recall and false-hit rate of each rule."""

import pytest

from bench.threshold_eval import always_metrics, corrected_false_hit_rate, metrics, verified_metrics

# Six toy pairs. Index:     0     1     2     3     4     5
SIMS = [0.99, 0.95, 0.90, 0.90, 0.80, 0.60]
LABELS = [1, 0, 1, 0, 1, 0]
VERIFIER = [0.1, 0.2, 0.9, 0.3, 0.95, 0.99]


def test_cosine_rule():
    # tau 0.85: hits are pairs 0-3 (labels 1, 0, 1, 0) -> TP 2, FP 2.
    # Pair 4 is label 1 but 0.80 < 0.85 -> FN 1.
    # precision 2/4 = 0.5, recall 2/3, false_hit_rate 2/4 = 0.5.
    m = metrics(SIMS, LABELS, 0.85)
    assert m["hits"] == 4
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["false_hit_rate"] == pytest.approx(0.5)


def test_verified_rule():
    # tau 0.85, p 0.5, tau_high 0.98:
    # pair 0: 0.99 >= 0.98 -> hit (label 1, TP). The verifier is not used above tau_high.
    # pair 1: grey zone, verifier 0.2 < 0.5 -> no hit (label 0, correctly rejected).
    # pair 2: grey zone, verifier 0.9 >= 0.5 -> hit (label 1, TP).
    # pair 3: grey zone, verifier 0.3 < 0.5 -> no hit (label 0).
    # pair 4: 0.80 < tau -> no hit; its 0.95 verifier is never used (label 1, FN).
    # pair 5: 0.60 < tau -> no hit; its 0.99 verifier is never used (label 0).
    # TP 2, FP 0, FN 1 -> precision 1.0, recall 2/3, false_hit_rate 0.0.
    m = verified_metrics(SIMS, VERIFIER, LABELS, tau=0.85, p=0.5, tau_high=0.98)
    assert m["hits"] == 2
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["false_hit_rate"] == pytest.approx(0.0)


def test_always_verify_rule():
    # tau 0.85, p 0.5, no tau_high shortcut: every pair at or above tau must pass the verifier.
    # pair 0: 0.99 >= tau but verifier 0.1 < 0.5 -> now rejected (label 1, FN).
    # pair 1: verifier 0.2 < 0.5 -> no hit (label 0).
    # pair 2: verifier 0.9 >= 0.5 -> hit (label 1, TP).
    # pair 3: verifier 0.3 < 0.5 -> no hit (label 0).
    # pair 4: 0.80 < tau -> no hit (label 1, FN).
    # pair 5: 0.60 < tau -> no hit (label 0).
    # TP 1, FP 0, FN 2 -> precision 1/1 = 1.0, recall 1/3, false_hit_rate 0/1 = 0.0.
    m = always_metrics(SIMS, VERIFIER, LABELS, tau=0.85, p=0.5)
    assert m["hits"] == 1
    assert m["false_hits"] == 0
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1 / 3)
    assert m["false_hit_rate"] == pytest.approx(0.0)


def test_false_hits_counted():
    # Cosine at tau 0.85 serves pairs 1 and 3, both label 0.
    assert metrics(SIMS, LABELS, 0.85)["false_hits"] == 2


def test_corrected_false_hit_rate():
    # 40 QQP false hits, but the audit says only half are really different: 20 real.
    # Plus 5 hard-negative false hits, out of 200 hits served -> (20 + 5) / 200 = 0.125.
    assert corrected_false_hit_rate(40, 0.5, 5, 200) == pytest.approx(0.125)
    # No hits served: nothing wrong.
    assert corrected_false_hit_rate(0, 0.5, 0, 0) == 0.0


def test_no_predicted_hits():
    # tau 0.999: nothing is served, so nothing is wrong, and nothing is caught.
    m = metrics(SIMS, LABELS, 0.999)
    assert m["hits"] == 0
    assert m["precision"] == 1.0
    assert m["false_hit_rate"] == 0.0
    assert m["recall"] == 0.0
