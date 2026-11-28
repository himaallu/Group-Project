"""Tests for the final verdict rules (src/multimodal/decide.py)."""

import inspect

import pytest

from src.multimodal.decide import decide, post_claim_label


@pytest.mark.parametrize("claim, status, expected", [
    ("contradicted", "match", "false"),
    ("contradicted", "other_event", "false"),
    ("contradicted", "unchecked", "false"),
    ("supported", "match", "true"),
    ("supported", "unchecked", "true"),
    ("supported", "other_event", "misleading"),
    ("unverified", "other_event", "misleading"),
    ("unverified", "match", "unverified"),
    ("unverified", "unchecked", "unverified"),
])
def test_rules_table(claim, status, expected):
    out = decide([claim], [0.8], {"status": status, "confidence": 0.7})
    assert out["label"] == expected
    assert out["context_status"] == status


def test_no_context_means_unchecked():
    assert decide(["supported"], [0.9], None)["label"] == "true"


def test_ai_score_cannot_enter_the_rules():
    """Design rule: decide() has no parameter for an image-authenticity score."""
    params = set(inspect.signature(decide).parameters)
    assert params == {"claim_labels", "claim_confs", "context"}
    assert not any("ai" in p.split("_") or "authentic" in p for p in params)


def test_several_claims():
    assert post_claim_label(["supported", "contradicted"], [0.9, 0.6]) == ("contradicted", 0.6)
    assert post_claim_label(["supported", "supported"], [0.9, 0.7]) == ("supported", 0.7)
    assert post_claim_label(["supported", "unverified"], [0.9, 0.5]) == ("unverified", 0.5)
    assert post_claim_label([], []) == ("unverified", 1.0)


def test_unknown_status_is_refused():
    with pytest.raises(ValueError):
        decide(["supported"], [0.9], {"status": "maybe"})
