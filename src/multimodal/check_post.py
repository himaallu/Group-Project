"""Check a whole post (text + photo) and return ONE explained verdict (H11).

What it does
    The end-to-end entry point of the combined system:

        1. Read the words: the post text plus any text written inside the photo
           (``read_image``, Qwen2.5-VL 4-bit) -> claims -> evidence -> NLI ->
           verdict head -> calibration (the existing ``src.pipeline`` steps).
        2. Photo context: find the photo in the offline library and check the
           caption against its web context (``photo_context``).
        3. Decide: the rules table in ``decide`` turns (1) and (2) into one label:
           true / false / misleading / unverified.
        4. AI label: P(AI-made) from the CLIP probe (``ai_label``), returned as a
           separate warning. It is computed AFTER ``decide`` and never passed to it.

    Every step can be given precomputed inputs (image text, photo embedding, AI
    score), so the evaluation can run each heavy model once over all posts.

Inputs
    text        the post's text or caption (English, Arabic or mixed)
    image_path  optional photo
    evidence    optional snippets for the claims (list -> used as is; None -> the
                offline index is searched)
    see ``check_post`` for the optional precomputed inputs.

Outputs
    {"final": {"label", "reason", "confidence", "claim_label", "context_status"},
     "claims": [per-claim results as in src.pipeline],
     "image_text": str,
     "context": {...} from photo_context.check_context,
     "ai": {"p_ai_made": float | None, "warning": bool}}

How to run
    python -m src.multimodal.check_post "Photo shows flooding in Dubai Metro today" --image post.jpg
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from src import pipeline
from src.eval.metrics import LABELS
from src.multimodal.decide import decide
from src.multimodal.photo_context import check_context, embed_images, find_context

OCR_MIN_WORDS = 4      # image text shorter than this (logos, watermarks) is ignored


def check_claim(claim: str, evidence: list | None, lang: str | None = None,
                with_explanation: bool = True) -> dict:
    """Verdict for one claim with the existing text pipeline (no claim extraction)."""
    snippets = pipeline.get_evidence(claim, evidence)
    nli = pipeline.score_nli(claim, snippets)
    label, probs = pipeline.calibrate(pipeline.verdict_probs(claim, snippets, nli))
    claim_lang = lang or pipeline.detect_language(claim)
    result = {"claim": claim, "language": claim_lang, "label": label,
              "confidence": float(probs[LABELS.index(label)]),
              "probs": {lab: float(p) for lab, p in zip(LABELS, probs)},
              "evidence": [{**s, **n} for s, n in zip(snippets, nli)]}
    if with_explanation:
        result["explanation"] = pipeline.explain(claim, label, snippets, nli, claim_lang)
    return result


def usable_image_text(text: str | None) -> str:
    """Image text worth checking (at least OCR_MIN_WORDS words), else ""."""
    text = (text or "").strip()
    return text if len(text.split()) >= OCR_MIN_WORDS else ""


def post_claims(text: str, image_text: str, lang: str | None, extract: bool) -> list[str]:
    """Claims of a post: extracted from the message, or the text itself (+ image text)."""
    message = "\n".join(t for t in (text.strip(), image_text) if t)
    if not message:
        return []
    if extract:
        return pipeline.extract_claims(message, lang or pipeline.detect_language(message))
    return [t for t in (text.strip(), image_text) if t]


def check_post(text: str = "", image_path: str | None = None, evidence: list | None = None,
               lang: str | None = None, *, image_text: str | None = None,
               photo_embedding: np.ndarray | None = None, context_snippets: list | None = None,
               p_ai_made: float | None = None, extract: bool = True,
               with_explanation: bool = True, use_image_text: bool = True) -> dict:
    """Fact-check one post (see module docstring).

    Args:
        text: post text or caption.
        image_path: photo file, optional.
        evidence: snippets for the claims; None searches the offline index.
        lang: language override.
        image_text: text already read from the photo (skips Qwen2.5-VL).
        photo_embedding: SigLIP 2 embedding of the photo (skips the SigLIP model).
        context_snippets: the photo's web context, if already known (skips the search).
        p_ai_made: AI score already computed (skips the CLIP probe).
        extract: split the message into claims (True) or treat the text as one claim.
        with_explanation: generate cited notes (loads Qwen3-8B; off for evaluation).
        use_image_text: add the photo's text to the claims.
    """
    # 1. Read the words (post text + text inside the photo).
    if use_image_text and image_text is None and image_path:
        from src.multimodal.read_image import read_text
        image_text = read_text(image_path)["text"]
    image_text = usable_image_text(image_text) if use_image_text else ""
    claims = [check_claim(c, evidence, lang, with_explanation)
              for c in post_claims(text, image_text, lang, extract)]

    # 2. Photo context.
    if context_snippets is None and (photo_embedding is not None or image_path):
        if photo_embedding is None:
            photo_embedding = embed_images([image_path])[0]
        found = find_context(photo_embedding)
        context_snippets = found["snippets"] if found else None
    context = check_context(text, context_snippets) if text else check_context("", None)

    # 3. Decide (no AI score goes in).
    final = decide([c["label"] for c in claims], [c["confidence"] for c in claims], context)

    # 4. AI label, shown separately.
    if p_ai_made is None and image_path:
        try:
            from src.multimodal.ai_label import ai_scores
            p_ai_made = float(ai_scores([image_path])[0])
        except FileNotFoundError:
            p_ai_made = None
    from src.multimodal.ai_label import WARN_AT
    ai = {"p_ai_made": None if p_ai_made is None else round(float(p_ai_made), 4),
          "warning": p_ai_made is not None and p_ai_made >= WARN_AT}
    return {"final": final, "claims": claims, "image_text": image_text, "context": context, "ai": ai}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("text")
    ap.add_argument("--image", default=None)
    ap.add_argument("--no-explanation", action="store_true")
    args = ap.parse_args()
    out = check_post(args.text, args.image, with_explanation=not args.no_explanation)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
