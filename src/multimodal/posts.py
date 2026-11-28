"""Load image + caption posts with their evidence (H11).

What it does
    Turns VERITE and M4FC records into "posts": one caption (the claim), one photo,
    text evidence for the claim and web context for the photo, plus the gold FINAL
    label for the whole post.

    VERITE evidence comes from the public RED-DOT release
    (github.com/stevejpapad/relevant-evidence-detection, data/VERITE/external_evidence):
        <true|false>_direct_<i>.json   Google text search with caption i
                                       (true = the true caption of image i,
                                        false = its miscaptioned caption)
        <true|false>_inverse_<i>.json  Google reverse image search for photo
                                       true_<i>.jpg or false_<i>.jpg
    The direct results become the claim's evidence and the inverse results become
    the photo's context. As in ``src/data/clean.py``, every result from a
    fact-checking site is dropped first: those pages already state the verdict
    (about a third of VERITE's evidence, Chrysidis et al. 2024).

    Gold final labels (CLAUDE.md §4 label words, then the H11 rules):
        VERITE  true -> true, miscaptioned -> false, out-of-context -> misleading
        M4FC    true / true_caption -> true, out-of-context -> misleading,
                manipulated/fake -> false, ai-generated -> false
    M4FC has no saved web evidence, so its posts only test reading text in images,
    abstention and the AI label.

Inputs
    data/processed/vision/verite.jsonl, data/processed/ar/m4fc_ar_test.jsonl,
    the RED-DOT folder (env TWINCHECK_REDDOT, default
    data/raw/red_dot/data/VERITE/external_evidence; clone it with
    ``git clone --depth 1 https://github.com/stevejpapad/relevant-evidence-detection data/raw/red_dot``).

Outputs
    List of post dicts:
        {"id", "source", "split", "language", "text", "image_file", "image_path",
         "evidence": [snippet], "context": [snippet] | None, "gold", "orig_label",
         "group"}
    with snippet = {"text", "url", "domain"}.

How to run
    python -m src.multimodal.posts --source verite --split test --limit 10
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from urllib.parse import urlparse

from src.data.clean import FACTCHECK_DOMAINS, is_factcheck_site
from src.eval.loaders import load_jsonl

VERITE_FILE = Path("data/processed/vision/verite.jsonl")
M4FC_FILE = Path("data/processed/ar/m4fc_ar_test.jsonl")
MAX_SNIPPETS = 10

VERITE_GOLD = {"true": "true", "miscaptioned": "false", "out-of-context": "misleading"}
M4FC_GOLD = {"true": "true", "true_caption": "true", "false (out-of-context)": "misleading",
             "false (manipulated/fake)": "false", "false (ai-generated)": "false"}
IMAGE_STEM = re.compile(r"^(true|false)_(\d+)$")


def reddot_dir() -> Path:
    """Folder with RED-DOT's ``*_direct_*.json`` and ``*_inverse_*.json`` files."""
    return Path(os.environ.get("TWINCHECK_REDDOT", "data/raw/red_dot/data/VERITE/external_evidence"))


def verite_image_dir() -> Path:
    """Folder with VERITE's original photos (true_<i>.jpg, false_<i>.jpg)."""
    return Path(os.environ.get("TWINCHECK_VERITE_IMAGES", "data/raw/vision/verite/images_extracted/images"))


def m4fc_image_dir() -> Path:
    """Folder with the cleaned M4FC photos (m4fc_<id>.jpg)."""
    return Path(os.environ.get("TWINCHECK_M4FC_IMAGES", "data/processed/vision/m4fc_images_f2_clean"))


def search_result_to_snippet(result: dict) -> dict:
    """One Google custom-search result -> {"text", "url", "domain"}.

    The text is the page title plus its snippet; for image results the URL is the
    page that shows the image (``image.contextLink``), not the image file.
    """
    title = (result.get("title") or "").strip()
    snippet = (result.get("snippet") or "").strip()
    text = title if not snippet or snippet == title else f"{title}. {snippet}"
    url = (result.get("image") or {}).get("contextLink") or result.get("link") or ""
    domain = urlparse(url).netloc.lower().removeprefix("www.") or (result.get("displayLink") or "")
    return {"text": text, "url": url, "domain": domain.removeprefix("www.")}


def reddot_snippets(name: str, folder: Path | None = None) -> list[dict] | None:
    """Cleaned snippets from one RED-DOT file, e.g. ``true_inverse_12``.

    Drops fact-checking sites and duplicate texts, keeps at most 10.
    Returns None when the file does not exist (evidence not downloaded).
    """
    path = (folder or reddot_dir()) / f"{name}.json"
    if not path.exists():
        return None
    results = json.loads(path.read_text(encoding="utf-8")) or []
    out, seen = [], set()
    for result in results:
        snip = search_result_to_snippet(result)
        if not snip["text"] or snip["text"].lower() in seen:
            continue
        if is_factcheck_site(snip, FACTCHECK_DOMAINS):
            continue
        seen.add(snip["text"].lower())
        out.append(snip)
    return out[:MAX_SNIPPETS]


def verite_evidence_names(image_file: str, orig_label: str) -> tuple[str, str]:
    """RED-DOT file names (claim evidence, photo context) for one VERITE record."""
    m = IMAGE_STEM.match(Path(image_file).stem)
    if not m:
        raise ValueError(f"unexpected VERITE image name: {image_file}")
    kind, i = m.groups()
    # The caption of a "true" or "out-of-context" record is image i's true caption;
    # a "miscaptioned" record carries image i's false caption.
    direct = f"{'false' if orig_label == 'miscaptioned' else 'true'}_direct_{i}"
    inverse = f"{kind}_inverse_{i}"
    return direct, inverse


def verite_posts(split: str | None = "test", limit: int | None = None) -> list[dict]:
    """VERITE records as posts (see module docstring)."""
    posts = []
    for rec in load_jsonl(VERITE_FILE):
        if split and rec["split"] != split:
            continue
        direct, inverse = verite_evidence_names(rec["image_file"], rec["orig_label"])
        posts.append({
            "id": rec["id"], "source": "verite", "split": rec["split"], "language": "en",
            "text": rec["claim"], "image_file": rec["image_file"],
            "image_path": str(verite_image_dir() / rec["image_file"]),
            "evidence": reddot_snippets(direct) or [],
            "context": reddot_snippets(inverse),
            "gold": VERITE_GOLD[rec["orig_label"]], "orig_label": rec["orig_label"],
            "group": IMAGE_STEM.match(Path(rec["image_file"]).stem).group(2),
        })
    return posts[:limit] if limit else posts


def m4fc_posts(limit: int | None = None) -> list[dict]:
    """M4FC Arabic test records as posts (no saved web evidence)."""
    posts = []
    for rec in load_jsonl(M4FC_FILE):
        if rec["orig_label"] not in M4FC_GOLD:
            continue
        image_file = Path(rec["image_path"]).name
        posts.append({
            "id": rec["id"], "source": "m4fc", "split": rec["split"], "language": rec["language"],
            "text": rec["claim"], "image_file": image_file,
            "image_path": str(m4fc_image_dir() / image_file),
            "evidence": [], "context": None,
            "gold": M4FC_GOLD[rec["orig_label"]], "orig_label": rec["orig_label"],
            "group": rec["id"],
        })
    return posts[:limit] if limit else posts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", choices=["verite", "m4fc"], default="verite")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()
    posts = verite_posts(args.split, args.limit) if args.source == "verite" else m4fc_posts(args.limit)
    for p in posts:
        print(json.dumps({**p, "evidence": len(p["evidence"]),
                          "context": None if p["context"] is None else len(p["context"])},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
