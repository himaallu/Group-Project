# src/nli: natural language inference (entail / contradict / neutral)

| File | Owner | What it does |
|---|---|---|
| `sample_gold.py`, `sheet_to_jsonl.py` | Author A | gold-pair sheet → `data/nli/gold_val.jsonl` |
| `score_zeroshot.py` | Author A | scores every (claim, snippet) pair with any NLI model → `features/nli_*/` |
| `build_ar_pairs.py` | Author C | Arabic weak pairs from X-FACT |
| `build_pairs.py` | Author D | balanced training pairs (train splits only, `_B` swaps as contradictions); v2 keeps a weak pair only if the zero-shot model agrees (`--filter-model`) and adds own-snippet hard neutrals |
| `train.py` | Author D | fine-tunes mDeBERTa-v3 (or XLM-R-large), `--version v1/v2`; gold macro-F1 before / after |
| `score.py` | Author D | `score_pairs(claims, snippets)` used by the pipeline; default model = zero-shot mDeBERTa (v2 tied with it), set `TWINS_NLI` to change |
| `gold_check.py` | Author A | scores any NLI feature files on the gold pairs |

Tests: `tests/nli/`.
