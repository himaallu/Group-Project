"""Post-level twins for the combined system (H11).

What it does
    Extends our twin method from claims to whole posts. Each twin changes ONE part
    of a VERITE post, so we know what the final label should do:

        twin  what changes                                   expected final label
        _IS   photo swapped for the photo of another event   misleading
              (VERITE's out-of-context photo for the same caption)
        _V    photo replaced by its Stable Diffusion VAE      same as the original's
              twin (same scene, AI fingerprint)               prediction
        _C    claim evidence replaced by the evidence of an  unverified
              unrelated post (no shared content word)
        _B    one place / person / year swapped in the claim contradicted -> false
              evidence (src/copies/swap.py; needs spaCy, --swap)

    _IS, _C and _B are made from TRUE test posts; _V from every test post whose
    photo has a VAE twin. Twins keep their source's split (test). The _IS photo is
    VERITE's out-of-context photo for the same caption, taken from the test or train
    split (nothing in H11 is trained on VERITE train) but never from validation,
    where the photo-context thresholds are fitted.

Inputs
    VERITE test posts (posts.py); VAE twin list data/copies/vision/verite_vae_twins.csv;
    for --swap: spaCy en_core_web_trf and features/entities_en.jsonl (name pools).

Outputs
    data/copies/multimodal/test.jsonl: one post per line, with extra fields
    {"base_id", "twin_type", "expected", "photo": {"file", "twin"}}.

How to run
    python -m src.multimodal.make_post_twins            # _IS, _V, _C
    python -m src.multimodal.make_post_twins --swap     # also _B
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from src.multimodal.posts import reddot_snippets, verite_image_dir, verite_posts

OUT = Path("data/copies/multimodal/test.jsonl")
TWIN_LIST = Path("data/copies/vision/verite_vae_twins.csv")
TWIN_DIR_DEFAULT = "data/processed/vision/verite/vae_reconstructed"
SEED = 42
CONTENT_WORD = re.compile(r"[A-Za-z]{5,}")


def as_original(post: dict) -> dict:
    """An original post in the twin file's format."""
    return {**post, "base_id": post["id"], "twin_type": None, "expected": post["gold"],
            "photo": {"file": post["image_file"], "twin": False}}


def image_swap_twin(post: dict, ooc_by_group: dict) -> dict | None:
    """_IS: the same caption and evidence with the out-of-context photo of its group."""
    ooc = ooc_by_group.get(post["group"])
    if ooc is None:
        return None
    return {**copy.deepcopy(as_original(post)), "id": f"{post['id']}_IS", "twin_type": "IS",
            "expected": "misleading", "image_file": ooc["image_file"],
            "image_path": ooc["image_path"], "context": ooc["context"],
            "photo": {"file": ooc["image_file"], "twin": False}}


def vae_twin(post: dict, twin_paths: dict) -> dict | None:
    """_V: the same post with the VAE twin of its photo. Expected label: unchanged."""
    path = twin_paths.get(post["image_file"])
    if path is None:
        return None
    return {**copy.deepcopy(as_original(post)), "id": f"{post['id']}_V", "twin_type": "V",
            "expected": "same_as_original", "image_path": path,
            "photo": {"file": post["image_file"], "twin": True}}


def unrelated_twin(post: dict, donors: list[dict], rng: random.Random) -> dict | None:
    """_C: evidence from a post of another photo with no shared content word."""
    words = {w.lower() for w in CONTENT_WORD.findall(post["text"])}
    options = [d for d in donors if d["group"] != post["group"] and d["evidence"]
               and not words & {w.lower() for w in CONTENT_WORD.findall(d["text"])}]
    if not options:
        return None
    donor = rng.choice(options)
    return {**copy.deepcopy(as_original(post)), "id": f"{post['id']}_C", "twin_type": "C",
            "expected": "unverified", "evidence": copy.deepcopy(donor["evidence"]),
            "donor_id": donor["id"]}


def swap_twins(posts: list[dict]) -> list[dict]:
    """_B twins via the R3 swap code (needs spaCy en_core_web_trf)."""
    from src.copies.make_twins import load_entities
    from src.copies.swap import build_pools, make_swap_twin
    from src.data.entities import load_nlp, record_entities
    from src.eval.loaders import load_jsonl

    train_ids = {r["id"] for r in load_jsonl("data/processed/en/multifc_train.jsonl")}
    entities = load_entities("features/entities_en.jsonl")
    pools = build_pools([row for i, row in entities.items() if i in train_ids])
    records = [{"id": p["id"], "claim": p["text"], "evidence": p["evidence"],
                "split": p["split"], "label": "supported"} for p in posts if p["evidence"]]
    rows = {r["id"]: r for r in record_entities(records, load_nlp())}
    twins = []
    by_id = {p["id"]: p for p in posts}
    for rec in records:
        made = make_swap_twin(rec, rows[rec["id"]], pools, SEED)
        if made:
            twin = {**copy.deepcopy(as_original(by_id[rec["id"]])), "id": f"{rec['id']}_B",
                    "twin_type": "B", "expected": "false", "evidence": made[0]["evidence"],
                    "swap": {k: made[1][k] for k in ("kind", "old", "new")}}
            twins.append(twin)
    return twins


def build(swap: bool = False, twin_dir: str = TWIN_DIR_DEFAULT) -> tuple[list[dict], Counter]:
    """All originals and twins for the VERITE test split."""
    posts = verite_posts("test")
    trues = [p for p in posts if p["gold"] == "true"]
    ooc_by_group = {p["group"]: p for split in ("test", "train") for p in verite_posts(split)
                    if p["orig_label"] == "out-of-context"}
    twin_names = pd.read_csv(TWIN_LIST)["original_filename"]
    twin_paths = {n: str(Path(twin_dir) / f"{Path(n).stem}_vae_twin.jpg") for n in twin_names}
    rng = random.Random(SEED)

    rows = [as_original(p) for p in posts]
    rows += [t for p in trues if (t := image_swap_twin(p, ooc_by_group))]
    rows += [t for p in posts if (t := vae_twin(p, twin_paths))]
    rows += [t for p in trues if (t := unrelated_twin(p, posts, rng))]
    if swap:
        rows += swap_twins(trues)
    return rows, Counter(r["twin_type"] or "original" for r in rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--swap", action="store_true", help="also make _B twins (needs spaCy)")
    ap.add_argument("--twin-dir", default=TWIN_DIR_DEFAULT, help="folder of *_vae_twin.jpg files")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    rows, counts = build(args.swap, args.twin_dir)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(dict(counts), "->", args.out)


if __name__ == "__main__":
    main()
