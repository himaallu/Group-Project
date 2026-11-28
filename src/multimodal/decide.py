"""Final verdict rules for a whole post (H11).

What it does
    Combines the claim verdicts from the text pipeline with the photo-context check
    into ONE post label, using a short, readable table:

        claim verdict (evidence)   photo context        final label
        contradicted               any                  false
        supported                  match / unchecked    true
        supported                  other_event          misleading  (real claim, wrong photo)
        unverified                 other_event          misleading
        unverified                 match / unchecked    unverified

    Several claims in one post: any contradicted claim makes the post "contradicted";
    all supported makes it "supported"; otherwise "unverified".

    By design (CLAUDE.md §3 and our RQ5 result) ``decide`` takes NO image-authenticity
    ("is it AI-made?") input, so an AI-looking photo can never change the label. The
    AI score is shown to the user separately by ``check_post``.

Inputs
    claim_labels   list of "supported" / "contradicted" / "unverified"
    claim_confs    matching list of confidences (probability of each label)
    context        dict from ``photo_context.check_context`` or None:
                   {"status": "match" | "other_event" | "unchecked", "confidence": float}

Outputs
    {"label": "true" | "false" | "misleading" | "unverified",
     "reason": str, "confidence": float, "claim_label": str, "context_status": str}

How to run
    from src.multimodal.decide import decide
    decide(["supported"], [0.81], {"status": "other_event", "confidence": 0.7})
"""

from __future__ import annotations

FINAL_LABELS = ("true", "false", "misleading", "unverified")
CONTEXT_STATUSES = ("match", "other_event", "unchecked")


def post_claim_label(claim_labels: list[str], claim_confs: list[float]) -> tuple[str, float]:
    """One claim label for the whole post, with its confidence.

    Any contradicted claim -> contradicted (confidence of the strongest such claim);
    all supported -> supported (confidence of the weakest); otherwise unverified.
    No claims at all -> unverified with confidence 1.0.
    """
    if not claim_labels:
        return "unverified", 1.0
    pairs = list(zip(claim_labels, claim_confs))
    contradicted = [c for lab, c in pairs if lab == "contradicted"]
    if contradicted:
        return "contradicted", max(contradicted)
    if all(lab == "supported" for lab, _ in pairs):
        return "supported", min(c for _, c in pairs)
    return "unverified", max(c for lab, c in pairs if lab == "unverified")


def decide(claim_labels: list[str], claim_confs: list[float], context: dict | None) -> dict:
    """Apply the final verdict table (module docstring) to one post."""
    claim, claim_conf = post_claim_label(claim_labels, claim_confs)
    status = (context or {}).get("status", "unchecked")
    if status not in CONTEXT_STATUSES:
        raise ValueError(f"unknown context status: {status}")
    ctx_conf = float((context or {}).get("confidence", 0.0))

    if claim == "contradicted":
        label, conf = "false", claim_conf
        reason = "The evidence contradicts the claim."
    elif status == "other_event":
        label, conf = "misleading", ctx_conf
        reason = ("The photo appears to come from a different event than the caption "
                  "describes.")
    elif claim == "supported":
        label, conf = "true", claim_conf
        reason = ("The evidence supports the claim"
                  + (" and the photo matches its context." if status == "match"
                     else "; the photo's context could not be checked."))
    else:
        label, conf = "unverified", claim_conf
        reason = "There is not enough evidence to decide."
    return {"label": label, "reason": reason, "confidence": round(float(conf), 4),
            "claim_label": claim, "context_status": status}
