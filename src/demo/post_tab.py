"""Demo page for whole posts (text + photo): one combined verdict card (H11).

What it does
    A small Gradio app next to Rathi's text demo (src/demo/app.py, not changed).
    The user uploads a photo and types the post's text. ``check_post`` then:
      1. reads any text written in the photo (Qwen2.5-VL-7B, 4-bit) and checks every
         claim with the text pipeline (evidence -> NLI -> verdict head -> calibration),
      2. looks the photo up in the offline library (SigLIP 2, 664 VERITE photos) and
         checks the caption against the photo's web context,
      3. combines both with the rules table in src/multimodal/decide.py,
      4. shows P(AI-made) from the CLIP probe as a SEPARATE warning that never
         changes the label (CLAUDE.md §3, RQ5).
    The card shows the final label (true / false / misleading / unverified), the
    reason, the photo-context result, the AI warning, and one card per claim
    (reused from app.py).

Inputs
    Typed / uploaded in the browser. Needs models/H11/clip_probe.joblib and
    models/H11/context_thresholds.json (see notebooks/H11_combined_colab.ipynb).

Outputs
    A local web page; ``--share`` prints a public gradio.live link.

How to run (repo root, GPU recommended)
    python -m src.demo.post_tab            # http://127.0.0.1:7861
    python -m src.demo.post_tab --share    # in Colab
"""

from __future__ import annotations

import argparse
import html

from src.demo.app import claim_card, dir_attrs, parse_evidence

FINAL_STYLE = {   # final label -> (shown text, colour)
    "true": ("True", "#1a7f37"),
    "false": ("False", "#cf222e"),
    "misleading": ("Misleading", "#bc4c00"),
    "unverified": ("Unverified", "#9a6700"),
}
CONTEXT_TEXT = {
    "match": "The photo's web context matches the caption.",
    "other_event": "The photo's web context describes a different event.",
    "unchecked": "Photo not found in the offline library, or its context was unclear: not checked.",
}


def ai_box(ai: dict) -> str:
    """The AI-made warning, visibly separate from the verdict."""
    if ai.get("p_ai_made") is None:
        return ""
    pct = round(100 * ai["p_ai_made"])
    if ai["warning"]:
        text = (f"<b>This photo may be AI-made</b> (P = {pct}%). This is a warning only: "
                "it does not change the verdict above, which is based on the evidence.")
        colour = "#fff8c5"
    else:
        text = f"No sign that the photo is AI-made (P = {pct}%)."
        colour = "#f6f8fa"
    return f'<div style="background:{colour};padding:6px 10px;border-radius:6px;margin:6px 0">{text}</div>'


def post_card(out: dict) -> str:
    """HTML for the result of ``check_post``."""
    final = out["final"]
    label, colour = FINAL_STYLE.get(final["label"], (final["label"], "#57606a"))
    pct = round(100 * float(final["confidence"]))
    context = out.get("context") or {}
    parts = [
        '<div style="border:2px solid #d0d7de;border-radius:10px;padding:14px;margin:8px 0">',
        f'<div style="font-size:1.3em"><span style="background:{colour};color:#fff;'
        f'padding:3px 12px;border-radius:14px">{label}</span> confidence {pct}%</div>',
        f'<p>{html.escape(final["reason"])}</p>',
        f'<p><b>Photo context:</b> {CONTEXT_TEXT.get(final["context_status"], "")}</p>',
    ]
    best = context.get("best_snippet")
    if best and final["context_status"] != "unchecked":
        link = (f' <a href="{html.escape(best["url"])}" target="_blank">'
                f'{html.escape(best.get("domain") or "source")}</a>' if best.get("url") else "")
        parts.append(f'<blockquote {dir_attrs(best["text"])}>{html.escape(best["text"][:300])}{link}</blockquote>')
    if out.get("image_text"):
        parts.append(f'<p><b>Text read from the photo:</b> <span {dir_attrs(out["image_text"])}>'
                     f'{html.escape(out["image_text"])}</span></p>')
    parts.append(ai_box(out.get("ai") or {}))
    parts.append("</div>")
    claims = "".join(claim_card(c) for c in out.get("claims", []) if "explanation" in c)
    return "".join(parts) + (f"<h4>Claims checked</h4>{claims}" if claims else "")


def run_post(text: str, image_path: str | None, evidence_text: str, lang: str) -> str:
    """What the Check button calls."""
    from src.multimodal.check_post import check_post

    if not (text or "").strip() and not image_path:
        return "<p>Type the post's text, upload its photo, or both.</p>"
    lang = None if lang in (None, "", "auto") else lang
    out = check_post(text or "", image_path, parse_evidence(evidence_text), lang)
    return post_card(out)


def build_app():
    """The Gradio page."""
    import gradio as gr

    with gr.Blocks(title="Post check") as app:
        gr.Markdown("# Check a post (text + photo)\nOne verdict for the whole post. "
                    "Whether the photo looks AI-made is shown separately and never "
                    "decides the verdict.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="filepath", label="Photo (optional)")
                text = gr.Textbox(label="Post text / caption", lines=3)
                evidence = gr.Textbox(label="Evidence (optional, one snippet per line; "
                                            "empty = search the offline library)", lines=3)
                lang = gr.Dropdown(["auto", "en", "ar", "mixed"], value="auto", label="Language")
                button = gr.Button("Check post", variant="primary")
            with gr.Column():
                output = gr.HTML()
        button.click(run_post, [text, image, evidence, lang], output)
    return app


def main() -> None:
    """CLI: launch the page."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7861)
    args = ap.parse_args()
    build_app().launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
