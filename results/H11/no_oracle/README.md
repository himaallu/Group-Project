# H11 · No-oracle photo lookup (Himasri, 6 Dec 2026)

1. **What ran:** `TWINCHECK_LIBRARY_EXCLUDE=test python -m src.multimodal.evaluate --stage recontext` (CPU): the photo library leaves out the 100 VERITE test photos (564 of 664 remain); photo context and the rules are redone for every VERITE post, reusing each post's claim label from `results/H11/preds.jsonl` (the claim check, incl. photo text, does not use the library). M4FC rows are unchanged; final confidence is not recomputed (null).
2. **Why:** in the main run the library contained the test photos, so every test photo found itself (oracle lookup).
3. **Result (VERITE test, 146 posts):** accuracy 24.7%, macro-F1 0.130: identical to the run without photo checks (0 fixed, 0 broken) and 6 posts worse than the oracle run (exact McNemar p = 0.031). Only 7 test photos still match a library photo (near-duplicates), 5 get a context decision. `_IS` → misleading 13.9% (29 of 36 swapped photos come from the training split, so still in the library); `_C` → unverified 97.8%; `_V` changed 0/72 (by design).
4. **Baselines:** majority class 37.0% (VERITE), 57.1% (M4FC); always "not true" 68.5% true-vs-not (VERITE). No run beats them.
5. **Files:** `preds.jsonl`, `metrics.json/csv`, `comparison.json` (paired vs oracle and no-photo runs, baselines).
