"""Evaluate the combined text + image system on posts and post-level twins (H11).

What it does
    Runs in stages, so each heavy model loads once and is freed before the next
    (a 16 GB Colab T4 cannot hold them all), and every stage is cached on disk:

        ocr      Qwen2.5-VL-7B (4-bit) reads text in every photo      -> features/multimodal/ocr_<model>.jsonl
                 (both caches move with env TWINCHECK_CACHE_DIR, e.g. to Google Drive)
        ai       CLIP probe P(AI-made) for every photo                -> features/multimodal/ai_scores.jsonl
        verdict  check_post on every post and twin (text pipeline,
                 photo context, rules), with the cached image text
                 and AI scores                                        -> results/H11/preds.jsonl
        metrics  numbers below                                         -> results/H11/metrics.json, metrics.csv

    Metrics (all rates are fractions; 95% bootstrap CIs, 1,000 resamples, seed 42):
        originals   4-class accuracy and macro-F1 of the final label; true-vs-not-true
                    accuracy; recall per gold label; photo-context coverage
                    (share not "unchecked") and accuracy where checked
        _IS twins   share labelled "misleading" (target 1) and share no longer "true"
        _V twins    post-level leakage: share whose final label differs from the
                    original's (target 0, since the AI score never enters the rules)
        _C twins    share labelled "unverified" (target 1)
        _B twins    share labelled "false" (target 1)
        AI label    warning rate on originals vs _V twins; M4FC ai-generated recall
        image text  share of photos with usable text (>= 4 words)

Inputs
    data/copies/multimodal/test.jsonl (make_post_twins.py), M4FC posts (posts.py),
    photo folders (env TWINCHECK_VERITE_IMAGES, TWINCHECK_M4FC_IMAGES; VAE twins via
    the twin file's image_path).

Outputs
    results/H11/preds.jsonl, results/H11/metrics.json, results/H11/metrics.csv

How to run
    python -m src.multimodal.evaluate --stage ocr --limit 10     # test on 10 posts first
    python -m src.multimodal.evaluate --stage ai
    python -m src.multimodal.evaluate --stage verdict
    python -m src.multimodal.evaluate --stage metrics
    python -m src.multimodal.evaluate --stage analysis   # paired vs no-photo run, diagnostics
    TWINCHECK_LIBRARY_EXCLUDE=test python -m src.multimodal.evaluate --stage recontext   # no oracle lookup
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.loaders import load_jsonl
from src.multimodal.decide import FINAL_LABELS
from src.multimodal.posts import m4fc_posts

TWINS_FILE = Path("data/copies/multimodal/test.jsonl")
AI_CACHE = Path(os.environ.get("TWINCHECK_CACHE_DIR", "features/multimodal")) / "ai_scores.jsonl"
OUT_DIR = Path("results/H11")
SEED, RESAMPLES = 42, 1000


def all_posts(limit: int | None = None) -> list[dict]:
    """VERITE originals + twins, then M4FC originals (M4FC has no twins)."""
    rows = load_jsonl(TWINS_FILE)
    m4fc = [{**p, "base_id": p["id"], "twin_type": None, "expected": p["gold"],
             "photo": {"file": p["image_file"], "twin": False}} for p in m4fc_posts()]
    rows = rows + m4fc
    return rows[:limit] if limit else rows


def unique_paths(posts: list[dict]) -> list[str]:
    """Every photo path, once, in a fixed order."""
    return sorted({p["image_path"] for p in posts if p.get("image_path")})


# ---------------------------------------------------------------- input checks

def check_inputs(posts: list[dict], stage: str) -> None:
    """Stop with a clear message if a stage would silently run without its inputs.

    Missing photos, RED-DOT files or the evidence library are skipped quietly by the
    lower-level code (by design, for single missing files), so a fresh Colab session
    that skipped step 2 would otherwise produce a full but meaningless run.
    """
    from src.multimodal.posts import reddot_dir
    from src.multimodal.read_image import image_key, load_cache

    paths = unique_paths(posts)
    present = [p for p in paths if Path(p).exists()]
    problems = []
    if paths and len(present) < 0.5 * len(paths):
        problems.append(f"only {len(present)}/{len(paths)} photos on disk: run step 2 (get_photos) in this session")
    if stage == "verdict":
        if any(p["source"] == "verite" for p in posts) and not any(reddot_dir().glob("*.json")):
            problems.append(f"no RED-DOT evidence in {reddot_dir()}: run the RED-DOT lines of step 2")
        # src.retrieval.index raises on import when the library is missing, and the
        # pipeline then quietly uses no evidence, so check the folder directly.
        index_dir = Path(os.environ.get("TWINCHECK_INDEX", "models/index_v1"))
        if any(p["source"] == "m4fc" for p in posts) and not (index_dir / "snippets.jsonl").exists():
            problems.append(f"no evidence library in {index_dir}: run the build_index download cell")
        ocr, ai = load_cache(), load_ai_cache()
        if present and sum(image_key(p) in ocr for p in present) < 0.5 * len(present):
            problems.append("image text missing for most photos: run --stage ocr first")
        if present and sum(p in ai for p in present) < 0.5 * len(present):
            problems.append("AI scores missing for most photos: run --stage ai first")
    if problems:
        raise SystemExit("Stopped before the " + stage + " stage:\n  - " + "\n  - ".join(problems)
                         + "\n(add --force to run anyway)")


# ---------------------------------------------------------------- stages

def stage_ocr(posts: list[dict]) -> None:
    from src.multimodal.read_image import read_texts, unload
    found = read_texts(unique_paths(posts))
    print(f"image text cached for {len(found)} photos")
    unload()


def load_ai_cache() -> dict[str, float]:
    if not AI_CACHE.exists():
        return {}
    return {r["path"]: r["p_ai_made"] for r in load_jsonl(AI_CACHE)}


def stage_ai(posts: list[dict], batch: int = 64) -> None:
    from src.multimodal.ai_label import ai_scores
    cache = load_ai_cache()
    todo = [p for p in unique_paths(posts) if p not in cache and Path(p).exists()]
    AI_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with AI_CACHE.open("a", encoding="utf-8") as f:
        for start in range(0, len(todo), batch):
            chunk = todo[start:start + batch]
            for path, p in zip(chunk, ai_scores(chunk)):
                f.write(json.dumps({"path": path, "p_ai_made": round(float(p), 4)}) + "\n")
    print(f"AI scores cached for {len(load_ai_cache())} photos")


def stage_verdict(posts: list[dict], out: Path) -> None:
    from src.multimodal.check_post import check_post
    from src.multimodal.photo_context import cached_embedding
    from src.multimodal.read_image import image_key, load_cache

    ocr, ai = load_cache(), load_ai_cache()
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in load_jsonl(out)} if out.exists() else set()
    with out.open("a", encoding="utf-8") as f:
        for p in posts:
            if p["id"] in done:
                continue
            is_verite = p["source"] == "verite"
            emb = cached_embedding(p["photo"]["file"], p["photo"]["twin"]) if is_verite else None
            result = check_post(
                p["text"], image_path=None,
                # VERITE: saved web evidence; M4FC: none saved, so search the offline index.
                evidence=p["evidence"] if is_verite else None,
                lang=p["language"],
                image_text=ocr.get(image_key(p["image_path"]), ""),
                photo_embedding=emb,
                context_snippets=None if emb is not None else [],
                p_ai_made=ai.get(p["image_path"]),
                extract=False, with_explanation=False)
            row = {"id": p["id"], "base_id": p["base_id"], "twin_type": p["twin_type"],
                   "source": p["source"], "gold": p["gold"], "orig_label": p["orig_label"],
                   "expected": p["expected"], "pred": result["final"]["label"],
                   "confidence": result["final"]["confidence"],
                   "claim_label": result["final"]["claim_label"],
                   "context_status": result["final"]["context_status"],
                   "image_text_used": bool(result["image_text"]),
                   "p_ai_made": result["ai"]["p_ai_made"], "ai_warning": result["ai"]["warning"]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    print(f"predictions -> {out}")


# ---------------------------------------------------------------- metrics

def share(mask) -> float | None:
    mask = np.asarray(mask, dtype=bool)
    return float(mask.mean()) if len(mask) else None


def bootstrap_ci(mask) -> tuple[float | None, float | None]:
    """95% bootstrap interval of a share."""
    mask = np.asarray(mask, dtype=float)
    if len(mask) == 0:
        return None, None
    rng = np.random.default_rng(SEED)
    means = rng.choice(mask, size=(RESAMPLES, len(mask)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def final_macro_f1(gold, pred) -> float:
    """Macro-F1 over the four final labels that occur in gold or pred."""
    from sklearn.metrics import f1_score
    labels = [lab for lab in FINAL_LABELS if lab in set(gold) | set(pred)]
    return float(f1_score(list(gold), list(pred), labels=labels, average="macro", zero_division=0))


def rate(name: str, mask, n_label: str = "n") -> dict:
    lo, hi = bootstrap_ci(mask)
    return {f"{name}": share(mask), f"{name}_ci_low": lo, f"{name}_ci_high": hi,
            f"{name}_{n_label}": int(len(np.asarray(mask)))}


def original_metrics(df: pd.DataFrame, source: str) -> dict:
    orig = df[(df["source"] == source) & df["twin_type"].isna()]
    out = {f"{source}_n": len(orig)}
    if orig.empty:
        return out
    out.update({f"{source}_{k}": v for k, v in rate("accuracy", orig["pred"] == orig["gold"]).items()})
    out[f"{source}_macro_f1"] = final_macro_f1(orig["gold"], orig["pred"])
    binary = (orig["pred"] == "true") == (orig["gold"] == "true")
    out.update({f"{source}_{k}": v for k, v in rate("true_vs_not_accuracy", binary).items()})
    for lab in FINAL_LABELS:
        sub = orig[orig["gold"] == lab]
        if len(sub):
            out[f"{source}_recall_{lab}"] = share(sub["pred"] == lab)
            out[f"{source}_context_coverage_{lab}"] = share(sub["context_status"] != "unchecked")
    checked = orig[orig["context_status"] != "unchecked"]
    if len(checked):
        right = np.where(checked["gold"] == "true", checked["context_status"] == "match",
                         checked["context_status"] == "other_event")
        out.update({f"{source}_{k}": v for k, v in rate("context_accuracy_checked", right).items()})
    out[f"{source}_image_text_share"] = share(orig["image_text_used"])
    out[f"{source}_pred_counts"] = orig["pred"].value_counts().to_dict()
    return out


def twin_metrics(df: pd.DataFrame) -> dict:
    out = {}
    pred_of = df[df["twin_type"].isna()].set_index("id")["pred"].to_dict()
    tw = df[df["twin_type"].notna()]
    if len(t := tw[tw["twin_type"] == "IS"]):
        out.update(rate("image_swap_misleading", t["pred"] == "misleading"))
        out.update(rate("image_swap_not_true", t["pred"] != "true"))
    if len(t := tw[tw["twin_type"] == "V"]):
        t = t[t["base_id"].isin(pred_of)]      # only twins whose original was scored
        out.update(rate("post_leakage", [p != pred_of[b] for p, b in zip(t["pred"], t["base_id"])]))
    if len(t := tw[tw["twin_type"] == "C"]):
        out.update(rate("unrelated_unverified", t["pred"] == "unverified"))
    if len(t := tw[tw["twin_type"] == "B"]):
        out.update(rate("swap_false", t["pred"] == "false"))
    return out


def ai_metrics(df: pd.DataFrame) -> dict:
    out = {}
    v_orig = df[(df["source"] == "verite") & df["twin_type"].isna() & df["p_ai_made"].notna()]
    v_twin = df[(df["twin_type"] == "V") & df["p_ai_made"].notna()]
    out["ai_warning_rate_verite_originals"] = share(v_orig["ai_warning"])
    out["ai_warning_rate_vae_twins"] = share(v_twin["ai_warning"])
    gen = df[(df["source"] == "m4fc") & (df["orig_label"] == "false (ai-generated)") & df["p_ai_made"].notna()]
    out["ai_warning_recall_m4fc_ai_generated"] = share(gen["ai_warning"])
    out["ai_warning_n_m4fc_ai_generated"] = len(gen)
    return out


def stage_metrics(preds: Path, out_dir: Path = OUT_DIR) -> dict:
    df = pd.DataFrame(load_jsonl(preds))
    df["twin_type"] = df["twin_type"].where(df["twin_type"].notna(), None)
    result = {**original_metrics(df, "verite"), **original_metrics(df, "m4fc"),
              **twin_metrics(df), **ai_metrics(df)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
    flat = {k: v for k, v in result.items() if not isinstance(v, dict)}
    pd.DataFrame([{"metric": k, "value": v} for k, v in flat.items()]).to_csv(out_dir / "metrics.csv", index=False)
    return result


def exact_mcnemar_p(fixed: int, broken: int) -> float:
    """Two-sided exact McNemar p-value (binomial test on the discordant pairs)."""
    from math import comb
    n, k = fixed + broken, min(fixed, broken)
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n))


def paired(preds: Path, reference: Path) -> dict:
    """Paired comparison of two runs on the VERITE test originals (accuracy, macro-F1, exact McNemar)."""
    df = pd.DataFrame(load_jsonl(preds))
    ref = {r["id"]: r for r in load_jsonl(reference)}
    orig = df[(df["source"] == "verite") & df["twin_type"].isna()]
    a_ok = (orig["pred"] == orig["gold"]).to_numpy()
    b_ok = np.array([ref[i]["pred"] == g for i, g in zip(orig["id"], orig["gold"])])
    fixed, broken = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    return {"reference": str(reference), "n": int(len(orig)),
            "accuracy": share(a_ok), "accuracy_reference": share(b_ok),
            "macro_f1": final_macro_f1(orig["gold"], orig["pred"]),
            "macro_f1_reference": final_macro_f1(orig["gold"], [ref[i]["pred"] for i in orig["id"]]),
            "fixed": fixed, "broken": broken, "mcnemar_exact_p": exact_mcnemar_p(fixed, broken)}


def trivial_baselines(preds: Path) -> dict:
    """Accuracy of label-only rules on the same posts (no model): majority class, always "not true"."""
    df = pd.DataFrame(load_jsonl(preds))
    out = {}
    for source in ("verite", "m4fc"):
        orig = df[(df["source"] == source) & df["twin_type"].isna()]
        if orig.empty:
            continue
        counts = orig["gold"].value_counts()
        out[source] = {"n": int(len(orig)), "gold_counts": counts.to_dict(),
                       "majority_label": counts.idxmax(),
                       "majority_accuracy": float(counts.max() / len(orig)),
                       "always_not_true_accuracy": float((orig["gold"] != "true").mean())}
    return out


def stage_recontext(preds: Path, out_dir: Path) -> None:
    """Redo only the photo-context step and the rules, reusing each post's claim label.

    Used with TWINCHECK_LIBRARY_EXCLUDE=test (no oracle photo lookup). The claim
    check (incl. text read from the photo) does not depend on the photo library,
    so its labels are reused; the final confidence is not recomputed (set to null).
    """
    from src.multimodal.decide import decide
    from src.multimodal.photo_context import cached_embedding, check_context, find_context, search_library

    posts = {p["id"]: p for p in all_posts()}
    print(f"search library: {len(search_library()[1])} photos")
    rows = []
    for r in load_jsonl(preds):
        p = posts[r["id"]]
        if p["source"] == "verite":
            emb = cached_embedding(p["photo"]["file"], p["photo"]["twin"])
            found = find_context(emb) if emb is not None else None
            ctx = check_context(p["text"], found["snippets"] if found else None)
            final = decide([r["claim_label"]], [1.0], ctx)
            r = {**r, "pred": final["label"], "context_status": final["context_status"],
                 "confidence": None, "library_match": found["library_file"] if found else None}
        rows.append(r)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "preds.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stage_metrics(out_dir / "preds.jsonl", out_dir)
    result = {"vs_oracle_run": paired(out_dir / "preds.jsonl", OUT_DIR / "preds.jsonl"),
              "vs_no_photo_run": paired(out_dir / "preds.jsonl", OUT_DIR / "run_without_photos" / "preds.jsonl"),
              "trivial_baselines": trivial_baselines(out_dir / "preds.jsonl"),
              "posts_with_library_match": int(sum(r.get("library_match") is not None for r in rows))}
    (out_dir / "comparison.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))


def stage_analysis(preds: Path, reference: Path) -> dict:
    """Extra numbers for the paper -> results/H11/analysis.json.

    reference: predictions of the same posts made WITHOUT photo checks
    (results/H11/run_without_photos/preds.jsonl), for a paired comparison.
    """
    from collections import Counter

    df = pd.DataFrame(load_jsonl(preds))
    ref = {r["id"]: r for r in load_jsonl(reference)}
    orig = df[(df["source"] == "verite") & df["twin_type"].isna()]
    out = {}

    # 1. With vs without the photo checks, same 146 VERITE posts (paired).
    with_ok = (orig["pred"] == orig["gold"]).to_numpy()
    without_ok = np.array([ref[i]["pred"] == g for i, g in zip(orig["id"], orig["gold"])])
    fixed, broken = int((with_ok & ~without_ok).sum()), int((~with_ok & without_ok).sum())
    out["photo_vs_no_photo"] = {
        "n": int(len(orig)), "accuracy_with": share(with_ok), "accuracy_without": share(without_ok),
        "macro_f1_with": final_macro_f1(orig["gold"], orig["pred"]),
        "macro_f1_without": final_macro_f1(orig["gold"], [ref[i]["pred"] for i in orig["id"]]),
        "fixed": fixed, "broken": broken, "mcnemar_exact_p": exact_mcnemar_p(fixed, broken)}
    for twin, target, name in (("C", "unverified", "unrelated_unverified"),
                               ("IS", "misleading", "image_swap_misleading")):
        t = df[df["twin_type"] == twin]
        out["photo_vs_no_photo"][f"{name}_with"] = share(t["pred"] == target)
        out["photo_vs_no_photo"][f"{name}_without"] = share([ref[i]["pred"] == target for i in t["id"]])

    # 2. What the photo-context check said, by gold label (VERITE originals).
    out["context_by_gold"] = {f"{g}|{c}": n for (g, c), n in
                              Counter(zip(orig["gold"], orig["context_status"])).items()}
    checked = orig[orig["context_status"] != "unchecked"]
    true_ok = (checked[checked["gold"] == "true"]["context_status"] == "match")
    other_ok = (checked[checked["gold"] != "true"]["context_status"] == "other_event")
    out["context_balanced_accuracy_checked"] = (share(true_ok) + share(other_ok)) / 2 \
        if len(true_ok) and len(other_ok) else None
    out["claim_label_by_gold"] = {f"{g}|{c}": n for (g, c), n in
                                  Counter(zip(orig["gold"], orig["claim_label"])).items()}

    # 3. Diagnostic only (rule order chosen AFTER seeing test results, so not a result):
    #    let "photo shows another event" override a "contradicted" claim.
    alt = np.where(orig["context_status"] == "other_event", "misleading", orig["pred"])
    out["diagnostic_context_first"] = {"accuracy": share(alt == orig["gold"].to_numpy()),
                                       "macro_f1": final_macro_f1(orig["gold"], alt),
                                       "note": "post-hoc rule order; must be re-fitted on validation before use"}

    # 4. AI score of each VERITE photo vs its VAE twin (paired, both photos scored).
    ai = load_ai_cache()
    pairs = []
    for path, p_twin in ai.items():
        if "vae_reconstructed" in path:
            name = Path(path).name.replace("_vae_twin.jpg", ".jpg")
            p_orig = next((p for q, p in ai.items() if q.endswith("/images/" + name)), None)
            if p_orig is not None:
                pairs.append((p_orig, p_twin))
    if pairs:
        a = np.array(pairs)
        out["ai_vae_pairs"] = {"n": int(len(a)), "mean_p_original": float(a[:, 0].mean()),
                               "mean_p_twin": float(a[:, 1].mean()),
                               "warnings_original": int((a[:, 0] >= 0.5).sum()),
                               "warnings_twin": int((a[:, 1] >= 0.5).sum())}

    # 5. M4FC: claim labels and the "always not true" base rate.
    m4 = df[df["source"] == "m4fc"]
    out["m4fc_claim_labels"] = m4["claim_label"].value_counts().to_dict()
    out["m4fc_not_true_base_rate"] = share(m4["gold"] != "true")
    out["trivial_baselines"] = trivial_baselines(preds)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "analysis.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["ocr", "ai", "verdict", "metrics", "analysis", "recontext"], required=True)
    ap.add_argument("--out-dir", default=str(OUT_DIR / "no_oracle"), help="output folder for --stage recontext")
    ap.add_argument("--limit", type=int, default=None, help="first N posts only (sample run)")
    ap.add_argument("--preds", default=str(OUT_DIR / "preds.jsonl"))
    ap.add_argument("--force", action="store_true", help="skip the input checks")
    args = ap.parse_args()
    posts = all_posts(args.limit)
    if args.stage == "recontext":
        stage_recontext(Path(args.preds), Path(args.out_dir))
        return
    if args.stage == "analysis":
        print(json.dumps(stage_analysis(Path(args.preds), OUT_DIR / "run_without_photos" / "preds.jsonl"),
                         indent=2, default=str))
        return
    if args.stage != "metrics" and not args.force:
        check_inputs(posts, args.stage)
    if args.stage == "ocr":
        stage_ocr(posts)
    elif args.stage == "ai":
        stage_ai(posts)
    elif args.stage == "verdict":
        stage_verdict(posts, Path(args.preds))
    else:
        print(json.dumps(stage_metrics(Path(args.preds)), indent=2, default=str))


if __name__ == "__main__":
    main()
