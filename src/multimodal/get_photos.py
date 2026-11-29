"""Rebuild the H11 photos in Colab from public sources (no shared Drive needed).

What it does
    The photos are not in git (size and licence), so this script recreates the three
    folders H11 reads, using the same sources and settings as F1/F2/Y1:

    verite  VERITE's 664 photos -> data/raw/vision/verite/images_extracted/images
            1) Hugging Face dataset stefpapad/VERITE (images.zip; gated: request access
               on the dataset page with your HF account first), else
            2) the VERITE authors' own method: download every true_url / false_url in
               VERITE_articles.csv (github.com/stevejpapad/image-text-verification),
               resized and saved exactly as their prepare_datasets.py does.
            Each file's MD5 is compared with F2's manifest
            (features/vision/verite/verite_image_embedding_manifest.csv) and the
            number of exact matches is printed.
    vae     the 218 VERITE VAE twins in data/copies/vision/verite_vae_twins.csv ->
            data/processed/vision/verite/vae_reconstructed/<stem>_vae_twin.jpg, with
            F2's settings: stabilityai/sd-vae-ft-mse, fp16, longest side scaled down to
            512 (multiple of 8, Lanczos), latent mode, encode -> decode, JPEG 95.
    m4fc    the 603 face-screened M4FC photos in data/processed/vision/m4fc_f2_clean_manifest.csv
            -> data/processed/vision/m4fc_images_f2_clean/, from each row's url_used,
            saved as RGB JPEG 95 like src/data/download_m4fc_images.py; SHA-256 is
            compared with the manifest.

    Photo lookup in the evaluation uses F2's cached SigLIP 2 embeddings, so these
    files are only needed for reading text in photos and for the AI score; a photo
    that cannot be downloaded is skipped there (reported, not fatal).

Inputs
    HF_TOKEN (environment) for the gated VERITE zip; internet access.

Outputs
    The three folders above. Not committed: data/raw/ is git-ignored, and the H11
    notebook only adds its own small outputs (models/H11, features/multimodal, ...).

How to run (repo root)
    python -m src.multimodal.get_photos verite --limit 10     # 10-photo check
    python -m src.multimodal.get_photos verite
    python -m src.multimodal.get_photos vae
    python -m src.multimodal.get_photos m4fc
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

VERITE_DIR = Path("data/raw/vision/verite/images_extracted/images")
VERITE_MANIFEST = Path("features/vision/verite/verite_image_embedding_manifest.csv")
VERITE_HF = "stefpapad/VERITE"
VERITE_GIT = "https://github.com/stevejpapad/image-text-verification"
VERITE_REPO = Path("data/raw/verite_repo")
TWIN_LIST = Path("data/copies/vision/verite_vae_twins.csv")
TWIN_DIR = Path("data/processed/vision/verite/vae_reconstructed")
VAE_NAME = "stabilityai/sd-vae-ft-mse"
M4FC_MANIFEST = Path("data/processed/vision/m4fc_f2_clean_manifest.csv")
M4FC_DIR = Path("data/processed/vision/m4fc_images_f2_clean")
HEADERS = {"User-Agent": "Mozilla/5.0 (research dataset download; student project)"}


def file_hash(path: Path, algo: str = "md5") -> str:
    """Hex digest of a file."""
    return hashlib.new(algo, path.read_bytes()).hexdigest()


def report(name: str, wanted: list[str], folder: Path, expected: dict[str, str] | None = None,
           algo: str = "md5") -> None:
    """Print how many wanted files exist and how many match the expected hash."""
    present = [n for n in wanted if (folder / n).exists()]
    line = f"{name}: {len(present)}/{len(wanted)} photos in {folder}"
    if expected:
        same = sum(file_hash(folder / n, algo) == expected.get(n) for n in present)
        line += f"; {same} byte-identical to the team's copy"
    print(line)
    missing = sorted(set(wanted) - set(present))
    if missing:
        print("  missing (skipped later):", ", ".join(missing[:15]), "..." if len(missing) > 15 else "")


# ---------------------------------------------------------------- VERITE

def verite_from_hf(folder: Path) -> bool:
    """Unzip VERITE's images.zip from Hugging Face. False if the token has no access."""
    from huggingface_hub import hf_hub_download
    try:
        zip_path = hf_hub_download(VERITE_HF, "images.zip", repo_type="dataset",
                                   token=os.environ.get("HF_TOKEN"))
    except Exception as err:          # gated and not approved, or no token
        print(f"Hugging Face copy not available ({type(err).__name__}); using the image URLs.")
        return False
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name and not member.endswith("/") and Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}:
                (folder / name).write_bytes(zf.read(member))
    return True


def save_like_verite_authors(content: bytes, path: Path) -> None:
    """Resize and save one photo exactly as VERITE's prepare_datasets.save_image does."""
    from PIL import Image

    img = Image.open(io.BytesIO(content))
    width, height = img.size
    if 2400 > width > 1200 or 2400 > height > 1200:
        img = img.resize((width // 2, height // 2))
    if width > 2400 or height > 2400:
        img = img.resize((width // 4, height // 4))
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(path)


def download(url: str) -> bytes | None:
    """Bytes of a URL, or None on any failure."""
    import requests
    if not isinstance(url, str) or not url.startswith("http"):
        return None
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        return r.content if r.status_code == 200 else None
    except requests.RequestException:
        return None


def verite_from_urls(folder: Path, names: set[str]) -> None:
    """Download the wanted photos from the URLs in VERITE_articles.csv."""
    if not VERITE_REPO.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", VERITE_GIT, str(VERITE_REPO)], check=True)
    articles = pd.read_csv(VERITE_REPO / "VERITE" / "VERITE_articles.csv", index_col=0)
    jobs = []
    for _, row in articles.iterrows():
        for kind in ("true", "false"):
            name = f"{kind}_{row['id']}.jpg"
            if name in names or f"{kind}_{row['id']}.jpeg" in names:
                jobs.append((row[f"{kind}_url"], folder / name))
    folder.mkdir(parents=True, exist_ok=True)

    def one(job):
        url, path = job
        if path.exists():
            return
        content = download(url)
        if content:
            try:
                save_like_verite_authors(content, path)
            except Exception:
                pass                       # not an image: counted as missing
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(one, jobs))


def get_verite(limit: int | None = None) -> None:
    """VERITE photos: Hugging Face zip if accessible, else the authors' URLs."""
    manifest = pd.read_csv(VERITE_MANIFEST)
    manifest["name"] = manifest["relative_path"].map(lambda p: Path(p).name)
    if limit:
        manifest = manifest.head(limit)
    wanted = manifest["name"].tolist()
    if not verite_from_hf(VERITE_DIR):
        verite_from_urls(VERITE_DIR, set(wanted))
    for name in wanted:                     # the one .jpeg file in F1's copy
        alt = VERITE_DIR / (Path(name).stem + ".jpg")
        if not (VERITE_DIR / name).exists() and alt.exists():
            shutil.copy(alt, VERITE_DIR / name)
    report("VERITE", wanted, VERITE_DIR, dict(zip(manifest["name"], manifest["md5"])))


# ---------------------------------------------------------------- VAE twins

def resize_for_vae(image, max_size: int = 512):
    """F2's resize: scale the longest side down to <= 512, sides a multiple of 8."""
    from PIL import Image

    image = image.convert("RGB")
    scale = min(max_size / max(image.size), 1.0)
    w = max(8, int(image.width * scale) // 8 * 8)
    h = max(8, int(image.height * scale) // 8 * 8)
    return image.resize((w, h), Image.Resampling.LANCZOS)


def get_vae_twins(limit: int | None = None) -> None:
    """Rebuild the VERITE VAE twins listed in verite_vae_twins.csv."""
    import numpy as np
    import torch
    from diffusers import AutoencoderKL
    from PIL import Image

    names = pd.read_csv(TWIN_LIST)["original_filename"].tolist()[:limit]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    vae = AutoencoderKL.from_pretrained(VAE_NAME, torch_dtype=dtype).to(device).eval()
    TWIN_DIR.mkdir(parents=True, exist_ok=True)
    made = []
    for name in names:
        src, out = VERITE_DIR / name, TWIN_DIR / f"{Path(name).stem}_vae_twin.jpg"
        if out.exists():
            made.append(out.name)
            continue
        if not src.exists():               # original could not be downloaded
            continue
        x = np.asarray(resize_for_vae(Image.open(src)), dtype=np.float32) / 255.0
        x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        with torch.inference_mode():
            latent = vae.encode(x.to(device, dtype)).latent_dist.mode()
            y = vae.decode(latent).sample          # F2 scales by the factor and back: no-op
        y = ((y / 2.0 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy() * 255)
        Image.fromarray(y.round().astype(np.uint8)).save(out, format="JPEG", quality=95)
        made.append(out.name)
    print(f"VAE twins: {len(made)}/{len(names)} in {TWIN_DIR}")


# ---------------------------------------------------------------- M4FC

def get_m4fc(limit: int | None = None) -> None:
    """M4FC face-screened photos from the URLs F2 used."""
    from PIL import Image

    manifest = pd.read_csv(M4FC_MANIFEST).head(limit) if limit else pd.read_csv(M4FC_MANIFEST)
    M4FC_DIR.mkdir(parents=True, exist_ok=True)

    def one(row):
        path = M4FC_DIR / row["filename"]
        if path.exists():
            return
        content = download(row["url_used"])
        if content:
            try:
                img = Image.open(io.BytesIO(content))
                img.load()
                img.convert("RGB").save(path, "JPEG", quality=95)
            except Exception:
                pass
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(one, manifest.to_dict("records")))
    report("M4FC", manifest["filename"].tolist(), M4FC_DIR,
           dict(zip(manifest["filename"], manifest["clean_sha256"])), algo="sha256")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["verite", "vae", "m4fc"])
    ap.add_argument("--limit", type=int, default=None, help="first N photos only (check run)")
    args = ap.parse_args()
    {"verite": get_verite, "vae": get_vae_twins, "m4fc": get_m4fc}[args.what](args.limit)


if __name__ == "__main__":
    main()
