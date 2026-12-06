"""Photo-context check: is this photo used in its real context? (H11)

What it does
    1. Find the photo in an offline library of known photos (VERITE's 664 photos)
       by SigLIP 2 image-embedding similarity. A near-identical photo (cosine
       >= MATCH_SIM) counts as found, so a re-encoded copy (for example a VAE twin)
       still finds its original.
    2. Take the found photo's web context: the pages a reverse image search returned
       for it (RED-DOT inverse results, fact-checking sites removed; see posts.py).
    3. Ask our NLI model whether that context supports or contradicts the post's
       caption (premise = context snippet, hypothesis = caption).

        status        when
        match         max entailment >= t_entail and >= max contradiction
        other_event   max contradiction >= t_contradict and > max entailment
        unchecked     photo not found, no context, or neither threshold reached

    The two thresholds are chosen on VERITE validation posts only
    (``fit_thresholds``), never on test, and saved to
    models/H11/context_thresholds.json.

Inputs
    features/vision/verite/verite_siglip_image_embedding.npy (+ manifest),
    features/vision/verite/verite_twin_siglip2_embedding.npy (rows follow
    data/copies/vision/verite_vae_twins.csv, the 218 twins kept in F2),
    RED-DOT inverse files (see posts.py). A new photo needs the SigLIP 2 model
    (``embed_images``, GPU recommended).

Outputs
    find_context  -> {"library_file", "similarity", "snippets"} or None
    check_context -> {"status", "confidence", "p_entail", "p_contradict",
                      "best_snippet", "n_snippets"}

How to run
    python -m src.multimodal.photo_context --fit       # thresholds from VERITE val
    python -m src.multimodal.photo_context --limit 10  # 10 test posts, printed
"""

from __future__ import annotations

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.multimodal.posts import reddot_snippets, verite_evidence_names, verite_posts

SIGLIP_NAME = "google/siglip2-so400m-patch14-384"
VERITE_EMB = Path("features/vision/verite/verite_siglip_image_embedding.npy")
VERITE_MANIFEST = Path("features/vision/verite/verite_image_embedding_manifest.csv")
TWIN_EMB = Path("features/vision/verite/verite_twin_siglip2_embedding.npy")
TWIN_LIST = Path("data/copies/vision/verite_vae_twins.csv")   # 218 kept twins, same row order as TWIN_EMB
THRESHOLDS_FILE = Path("models/H11/context_thresholds.json")
MATCH_SIM = 0.90          # cosine needed to say "this is the same photo"
DEFAULT_THRESHOLDS = {"t_entail": 0.5, "t_contradict": 0.5}


def _normalise(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-12)


@lru_cache(maxsize=1)
def library() -> tuple[np.ndarray, list[str]]:
    """(unit-length SigLIP 2 embeddings, file names) of the 664 VERITE photos."""
    emb = _normalise(np.load(VERITE_EMB).astype(np.float32))
    names = [Path(p).name for p in pd.read_csv(VERITE_MANIFEST)["relative_path"]]
    if len(names) != len(emb):
        raise ValueError("VERITE embedding manifest and array lengths differ")
    return emb, names


def excluded_photos() -> set[str]:
    """Photos left out of the search library (env TWINCHECK_LIBRARY_EXCLUDE, e.g. "test").

    By default the library holds all 664 VERITE photos, so a test photo finds
    itself: an oracle lookup. Excluding the test split simulates a realistic
    library that has never seen the photos being checked.
    """
    splits = [x.strip() for x in os.environ.get("TWINCHECK_LIBRARY_EXCLUDE", "").split(",") if x.strip()]
    return {p["image_file"] for split in splits for p in verite_posts(split)}


@lru_cache(maxsize=1)
def search_library() -> tuple[np.ndarray, list[str]]:
    """The library that photo lookup searches: all VERITE photos minus excluded_photos()."""
    emb, names = library()
    drop = excluded_photos()
    keep = [i for i, n in enumerate(names) if n not in drop]
    return emb[keep], [names[i] for i in keep]


@lru_cache(maxsize=1)
def _twin_index() -> tuple[np.ndarray, dict[str, int]]:
    emb = _normalise(np.load(TWIN_EMB).astype(np.float32))
    names = pd.read_csv(TWIN_LIST)["original_filename"].tolist()
    if len(names) != len(emb):
        raise ValueError("twin list and twin embedding lengths differ")
    return emb, {name: i for i, name in enumerate(names)}


def cached_embedding(image_file: str, twin: bool = False) -> np.ndarray | None:
    """Stored SigLIP 2 embedding of a VERITE photo (or of its VAE twin), if any."""
    if twin:
        emb, index = _twin_index()
        return emb[index[image_file]] if image_file in index else None
    emb, names = library()
    return emb[names.index(image_file)] if image_file in names else None


def embed_images(paths: list[str], batch: int = 16) -> np.ndarray:
    """SigLIP 2 image embeddings (unit length) for new photos."""
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(SIGLIP_NAME).to(device).eval()
    processor = AutoProcessor.from_pretrained(SIGLIP_NAME)
    out = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch):
            images = [Image.open(p).convert("RGB") for p in paths[start:start + batch]]
            feats = model.get_image_features(**processor(images=images, return_tensors="pt").to(device))
            if not torch.is_tensor(feats):     # transformers 5 returns an output object
                feats = feats.pooler_output
            out.append(_normalise(feats.float().cpu().numpy()))
    return np.concatenate(out) if out else np.zeros((0, 1152), dtype=np.float32)


def find_context(query: np.ndarray, min_sim: float = MATCH_SIM) -> dict | None:
    """Nearest library photo and its web context, or None if nothing is close enough."""
    emb, names = search_library()
    sims = emb @ _normalise(np.asarray(query, dtype=np.float32))
    best = int(sims.argmax())
    if float(sims[best]) < min_sim:
        return None
    _, inverse = verite_evidence_names(names[best], "true")
    return {"library_file": names[best], "similarity": round(float(sims[best]), 4),
            "snippets": reddot_snippets(inverse) or []}


def load_thresholds() -> dict:
    """Thresholds fitted on validation, or the defaults if not fitted yet."""
    if THRESHOLDS_FILE.exists():
        return json.loads(THRESHOLDS_FILE.read_text())
    return dict(DEFAULT_THRESHOLDS)


def status_from_scores(p_entail: float, p_contradict: float, thresholds: dict) -> tuple[str, float]:
    """Context status and its confidence from the strongest entail / contradict scores."""
    if p_contradict >= thresholds["t_contradict"] and p_contradict > p_entail:
        return "other_event", p_contradict
    if p_entail >= thresholds["t_entail"] and p_entail >= p_contradict:
        return "match", p_entail
    return "unchecked", max(p_entail, p_contradict)


def nli_scores(caption: str, snippets: list[dict], nli=None) -> list[dict]:
    """NLI probabilities for each (context snippet, caption) pair."""
    if not snippets:
        return []
    if nli is None:
        from src.nli.score import score_pairs as nli
    return list(nli([caption] * len(snippets), [s["text"] for s in snippets]))


def check_context(caption: str, snippets: list[dict] | None, nli=None,
                  thresholds: dict | None = None, scores: list[dict] | None = None) -> dict:
    """Does the photo's web context support or contradict the caption?

    Args:
        caption: the post's caption (the claim about the photo).
        snippets: the photo's context snippets, or None if the photo was not found.
        nli: NLI function ``(claims, snippets) -> [{"p_entail", "p_contradict", ...}]``;
            default ``src.nli.score.score_pairs``.
        thresholds: {"t_entail", "t_contradict"}; default ``load_thresholds()``.
        scores: precomputed NLI scores for these snippets (skips the model).
    """
    thresholds = thresholds or load_thresholds()
    if not snippets:
        return {"status": "unchecked", "confidence": 0.0, "p_entail": 0.0, "p_contradict": 0.0,
                "best_snippet": None, "n_snippets": 0}
    scores = scores if scores is not None else nli_scores(caption, snippets, nli)
    i_e = max(range(len(scores)), key=lambda i: scores[i]["p_entail"])
    i_c = max(range(len(scores)), key=lambda i: scores[i]["p_contradict"])
    p_e, p_c = scores[i_e]["p_entail"], scores[i_c]["p_contradict"]
    status, conf = status_from_scores(p_e, p_c, thresholds)
    best = snippets[i_c] if status == "other_event" else snippets[i_e]
    return {"status": status, "confidence": round(float(conf), 4), "p_entail": float(p_e),
            "p_contradict": float(p_c), "best_snippet": best, "n_snippets": len(snippets)}


def fit_thresholds(posts: list[dict], nli=None, grid=None) -> dict:
    """Pick (t_entail, t_contradict) on validation posts.

    Target: the photo context should be "match" for true posts and "other_event"
    for miscaptioned / out-of-context posts. Score = balanced accuracy over the two
    groups, counting "unchecked" as wrong, among posts whose photo has context.
    """
    grid = grid or [round(float(x), 2) for x in np.arange(0.1, 0.95, 0.05)]
    rows = []
    for p in posts:
        found = find_context(cached_embedding(p["image_file"]))
        snippets = found["snippets"] if found else None
        if snippets:
            rows.append((p["gold"] == "true", nli_scores(p["text"], snippets, nli)))
    best = (-1.0, dict(DEFAULT_THRESHOLDS))
    for te in grid:
        for tc in grid:
            th = {"t_entail": te, "t_contradict": tc}
            hits = {True: [], False: []}
            for is_true, scores in rows:
                p_e = max(s["p_entail"] for s in scores)
                p_c = max(s["p_contradict"] for s in scores)
                status, _ = status_from_scores(p_e, p_c, th)
                hits[is_true].append(status == ("match" if is_true else "other_event"))
            if not hits[True] or not hits[False]:
                continue
            bal = (np.mean(hits[True]) + np.mean(hits[False])) / 2
            if bal > best[0]:
                best = (float(bal), th)
    n_true = sum(is_true for is_true, _ in rows)
    return {**best[1], "val_balanced_accuracy": round(best[0], 4), "n_val_posts": len(rows),
            "n_val_true_with_context": n_true, "n_val_false_with_context": len(rows) - n_true}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", action="store_true", help="fit thresholds on VERITE val")
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()
    if args.fit:
        result = fit_thresholds(verite_posts("val"))
        THRESHOLDS_FILE.parent.mkdir(parents=True, exist_ok=True)
        THRESHOLDS_FILE.write_text(json.dumps(result, indent=2))
        print(result)
        return
    for p in verite_posts("test", args.limit):
        found = find_context(cached_embedding(p["image_file"]))
        ctx = check_context(p["text"], found["snippets"] if found else None)
        print(p["id"], p["gold"], ctx["status"], ctx["confidence"], ctx["n_snippets"])


if __name__ == "__main__":
    main()
