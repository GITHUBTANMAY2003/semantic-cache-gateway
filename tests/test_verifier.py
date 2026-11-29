"""Tests for the real cross-encoder verifier (slow: they load the model once for this file)."""

import time

import pytest

from gateway.config import Settings

Q = "How do I reset my password?"
PARAPHRASE = "how can i reset my password"
LOOK_ALIKE = "How do I reset my username?"


@pytest.fixture(scope="module")
def verifier():
    # Imported here so `-m "not slow"` never imports torch.
    from gateway.verifier import Verifier

    return Verifier(Settings(_env_file=None).verifier_model)


@pytest.mark.slow
def test_paraphrase_scores_higher_than_look_alike(verifier):
    assert verifier.score(Q, PARAPHRASE) > verifier.score(Q, LOOK_ALIKE)


@pytest.mark.slow
def test_default_p_verify_separates_paraphrase_and_look_alike(verifier):
    p_verify = Settings(_env_file=None).p_verify
    assert verifier.score(Q, PARAPHRASE) >= p_verify
    assert verifier.score(Q, LOOK_ALIKE) < p_verify


@pytest.mark.slow
def test_scores_are_floats_in_unit_range(verifier):
    for score in (verifier.score(Q, PARAPHRASE), verifier.score(Q, LOOK_ALIKE)):
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0


@pytest.mark.slow
def test_report_one_score_time(verifier):
    verifier.score(Q, PARAPHRASE)  # warm-up: the first call is slower
    start = time.perf_counter()
    verifier.score(Q, PARAPHRASE)
    # Run with -s to see this line.
    print(f"\nverifier.score: {(time.perf_counter() - start) * 1000:.1f} ms")
