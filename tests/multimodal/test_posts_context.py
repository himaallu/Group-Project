"""Tests for the post loader, photo-context check and check_post wiring (H11).

They use no model and no download: NLI is replaced by a small stand-in.
"""

import json

import numpy as np
import pytest

from src.multimodal import check_post as cp
from src.multimodal.photo_context import check_context, status_from_scores
from src.multimodal.posts import reddot_snippets, search_result_to_snippet, verite_evidence_names

TH = {"t_entail": 0.5, "t_contradict": 0.5}


def test_evidence_file_names():
    assert verite_evidence_names("true_7.jpg", "true") == ("true_direct_7", "true_inverse_7")
    assert verite_evidence_names("true_7.jpg", "miscaptioned") == ("false_direct_7", "true_inverse_7")
    assert verite_evidence_names("false_7.jpg", "out-of-context") == ("true_direct_7", "false_inverse_7")
    with pytest.raises(ValueError):
        verite_evidence_names("photo.jpg", "true")


def test_search_result_to_snippet_uses_page_not_image_url():
    snip = search_result_to_snippet({
        "title": "Floods in Dubai", "snippet": "Heavy rain closed roads.",
        "link": "https://cdn.example.com/a.jpg",
        "image": {"contextLink": "https://www.gulfnews.com/uae/floods"}})
    assert snip == {"text": "Floods in Dubai. Heavy rain closed roads.",
                    "url": "https://www.gulfnews.com/uae/floods", "domain": "gulfnews.com"}


def test_reddot_snippets_drop_factcheck_sites(tmp_path):
    results = [
        {"title": "Claim is false", "link": "https://www.snopes.com/fact-check/x/"},
        {"title": "Same story", "link": "https://news.example.com/a"},
        {"title": "Same story", "link": "https://news.example.com/b"},
        {"title": "Reuters check", "link": "https://www.reuters.com/fact-check/y"},
    ]
    (tmp_path / "true_inverse_1.json").write_text(json.dumps(results))
    out = reddot_snippets("true_inverse_1", tmp_path)
    assert [s["url"] for s in out] == ["https://news.example.com/a"]
    assert reddot_snippets("missing_file", tmp_path) is None


@pytest.mark.parametrize("p_e, p_c, status", [
    (0.8, 0.1, "match"), (0.1, 0.8, "other_event"), (0.3, 0.3, "unchecked"),
    (0.6, 0.6, "match"),          # tie goes to match: contradiction must be strictly higher
])
def test_status_from_scores(p_e, p_c, status):
    assert status_from_scores(p_e, p_c, TH)[0] == status


def test_check_context_without_snippets_is_unchecked():
    assert check_context("caption", None, thresholds=TH)["status"] == "unchecked"
    assert check_context("caption", [], thresholds=TH)["status"] == "unchecked"


def test_check_context_with_scores():
    snippets = [{"text": "a"}, {"text": "b"}]
    scores = [{"p_entail": 0.1, "p_contradict": 0.9}, {"p_entail": 0.2, "p_contradict": 0.1}]
    out = check_context("caption", snippets, thresholds=TH, scores=scores)
    assert out["status"] == "other_event" and out["best_snippet"] == {"text": "a"}


def test_usable_image_text():
    assert cp.usable_image_text("SALE") == ""
    assert cp.usable_image_text("Metro closed all lines today") == "Metro closed all lines today"


def test_check_post_wiring(monkeypatch):
    """Image text becomes a claim; the AI score is reported but does not set the label."""
    def fake_claim(claim, evidence, lang=None, with_explanation=True):
        return {"claim": claim, "label": "supported", "confidence": 0.8}
    monkeypatch.setattr(cp, "check_claim", fake_claim)
    out_low = cp.check_post("Caption text", image_text="Text written inside the photo",
                            context_snippets=[], p_ai_made=0.05, extract=False)
    out_high = cp.check_post("Caption text", image_text="Text written inside the photo",
                             context_snippets=[], p_ai_made=0.97, extract=False)
    assert [c["claim"] for c in out_low["claims"]] == ["Caption text", "Text written inside the photo"]
    assert out_low["final"]["label"] == out_high["final"]["label"] == "true"
    assert out_high["ai"]["warning"] and not out_low["ai"]["warning"]


def test_check_post_finds_context_from_embedding(monkeypatch):
    monkeypatch.setattr(cp, "check_claim",
                        lambda c, e, lang=None, with_explanation=True:
                        {"claim": c, "label": "unverified", "confidence": 0.6})
    monkeypatch.setattr(cp, "find_context",
                        lambda emb: {"library_file": "x.jpg", "similarity": 1.0,
                                     "snippets": [{"text": "other event"}]})
    monkeypatch.setattr(cp, "check_context",
                        lambda text, snips: {"status": "other_event", "confidence": 0.9})
    out = cp.check_post("Caption", photo_embedding=np.ones(4), p_ai_made=0.1, extract=False)
    assert out["final"]["label"] == "misleading"
