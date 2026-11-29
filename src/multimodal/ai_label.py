"""AI-made photo label (H11): shown to the user, never used for the verdict.

What it does
    Re-fits the F3/F5 CLIP ViT-L/14 linear probe (UnivFD design) on the 9,000
    GenImage training images stored in data/processed/vision/genimage_debiased96_jpeg.pkl
    (the same pixel-only 96 px JPEGs every detector was trained on), saves it to
    models/H11/clip_probe.joblib, and scores new photos with P(AI-made).

    New photos get the same treatment as the training images before scoring:
    centre square crop, 96 x 96 bicubic, JPEG re-save. (F3 used real-photo JPEG
    tables; here a fixed quality of 90 is used, a small simplification.)

    By design (CLAUDE.md §3, RQ5) this score is returned next to the verdict as a
    warning and is never an input to ``decide``.

Inputs
    GenImage manifests + the 96 px cache (both in git); photos to score.

Outputs
    fit_probe() -> {"val_accuracy", "val_auroc", ...}, also saved to results/H11/ai_probe.json
    ai_scores(paths) -> np.ndarray of P(AI-made), one per photo

How to run
    python -m src.multimodal.ai_label --fit
    python -m src.multimodal.ai_label --score photo1.jpg photo2.jpg
"""

from __future__ import annotations

import argparse
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

CLIP_NAME = "openai/clip-vit-large-patch14"
CACHE = Path("data/processed/vision/genimage_debiased96_jpeg.pkl")
PROBE = Path("models/H11/clip_probe.joblib")
METRICS = Path("results/H11/ai_probe.json")
WARN_AT = 0.5   # P(AI-made) at or above this shows the warning


def preprocess(image):
    """Centre square crop, 96 x 96 bicubic, JPEG (quality 90) round trip."""
    from PIL import Image

    image = image.convert("RGB")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize((96, 96), Image.BICUBIC)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


@lru_cache(maxsize=1)
def _clip():
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
    return model, CLIPProcessor.from_pretrained(CLIP_NAME), device


def clip_features(images: list, batch: int = 64) -> np.ndarray:
    """Unit-length CLIP image embeddings (projected, 768-d) for PIL images."""
    import torch

    model, processor, device = _clip()
    out = []
    with torch.inference_mode():
        for start in range(0, len(images), batch):
            pixels = processor(images=images[start:start + batch], return_tensors="pt")["pixel_values"]
            # Same as get_image_features in transformers 4.x, written out because
            # transformers 5 returns an output object there instead of a tensor.
            pooled = model.vision_model(pixel_values=pixels.to(device)).pooler_output
            feats = model.visual_projection(pooled).float().cpu().numpy()
            out.append(feats / np.linalg.norm(feats, axis=1, keepdims=True))
    return np.concatenate(out)


def _cached_images(split: str):
    from PIL import Image

    from src.vision.detectors import load_cache, manifest_rows
    rows = manifest_rows(split)
    blobs = load_cache(CACHE, rows["md5"].tolist())
    images = [Image.open(io.BytesIO(b)).convert("RGB") for b in blobs]
    return images, (rows["class_name"] == "fake").astype(int).to_numpy()


def fit_probe(path: Path = PROBE) -> dict:
    """Fit the logistic-regression probe on GenImage train and check it on validation."""
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    x_tr, y_tr = _cached_images("train")
    probe = LogisticRegression(max_iter=2000, random_state=42).fit(clip_features(x_tr), y_tr)
    x_va, y_va = _cached_images("validation")
    p_va = probe.predict_proba(clip_features(x_va))[:, 1]
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(probe, path)
    result = {"val_accuracy": round(float(((p_va >= 0.5) == y_va).mean()), 4),
              "val_auroc": round(float(roc_auc_score(y_va, p_va)), 4),
              "n_train": int(len(y_tr)), "n_val": int(len(y_va)), "path": str(path)}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(result, indent=2))      # so the paper's number has a file
    return result


@lru_cache(maxsize=1)
def _probe():
    import joblib
    if not PROBE.exists():
        raise FileNotFoundError(f"{PROBE} missing: run python -m src.multimodal.ai_label --fit")
    return joblib.load(PROBE)


def ai_scores(paths: list[str]) -> np.ndarray:
    """P(AI-made) for each photo path."""
    from PIL import Image

    images = [preprocess(Image.open(p)) for p in paths]
    return _probe().predict_proba(clip_features(images))[:, 1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--score", nargs="*", default=[])
    args = ap.parse_args()
    if args.fit:
        print(json.dumps(fit_probe(), indent=2))
    if args.score:
        for path, p in zip(args.score, ai_scores(args.score)):
            print(f"{path}\tP(AI-made) = {p:.3f}")


if __name__ == "__main__":
    main()
