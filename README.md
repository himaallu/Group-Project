# One-change twins for testing multilingual fact-checking

Code, processed data, twins and result files for the paper
*Does the Verdict Change When the Evidence Changes? Testing Multilingual Fact-Checking
with One-Change Twins and Quantised Language Models*.

A **twin** is a copy of a real claim, image or post in which exactly one thing is changed
(the evidence, the wording, the language, or how a photo was encoded), so the correct change
in the verdict is known in advance. The repository contains:

- a claim-checking pipeline for English, Arabic and mixed text (claim extraction, retrieval,
  reranking, natural language inference, a verdict head trained with a twin loss, calibration,
  cited explanations);
- AI-image detectors (ResNet-50, ViT-B/16, CLIP probe) and an authenticity-leakage test;
- a whole-post verdict that combines the claim check with a photo-context check, and keeps the
  AI-image score out of the decision;
- the twins, the evaluation code and every result file behind the paper's numbers.

## Setup

Python 3.11.

```bash
pip install -r requirements.txt
python -m pytest -q
```

Large language models (Qwen3-8B/4B, Qwen2.5-VL-7B) run 4-bit quantised with bitsandbytes and
need a single 16 GB GPU; everything else runs on CPU. The fine-tuned reranker, the NLI
checkpoints and the offline evidence index are downloaded from the Hugging Face Hub by the code.

## Data

All datasets are public; their raw files are not redistributed. See `data/README.md` for the
download and conversion scripts. Processed data in the shared record format is in
`data/processed/`, twins in `data/copies/`, NLI pairs in `data/nli/`, cached features in
`features/`, and trained heads and probes in `models/`.

| Dataset | Use | Licence |
|---|---|---|
| MultiFC | main English data, text twins | research use (cite the paper) |
| AVeriTeC | second English test set | CC BY-NC 4.0 |
| X-FACT (Arabic) | Arabic test | see authors' release |
| M4FC (Arabic) | real Arabic test, post check | see authors' release |
| GenImage (subset) | AI-image detectors | CC BY-NC-SA 4.0 |
| VERITE + RED-DOT evidence | image twins, leakage, post verdict | research use |

VERITE and M4FC photos are rebuilt from public sources with
`python -m src.multimodal.get_photos {verite,vae,m4fc}`.

## Reproducing the paper

`bash run_all.sh` runs the pipeline stage by stage and skips stages whose inputs are missing.
Each result folder holds a `README.md` with what ran, the settings and the key numbers.
Folder names are experiment identifiers:

| Paper section | Result folders |
|---|---|
| Data, label mapping, cleaning (3.1–3.2) | `results/R1`, `results/Y1` |
| Text twins (3.3, Table 2) | `results/R3`, `results/Y4` |
| Image and post twins (3.4) | `results/F2`, `results/H11` |
| Quality checks and gold sets (3.5) | `results/H4` (twin hand-check), `results/H2`, `results/Y2`, `results/Y3` |
| Reranker, NLI, retrieval, explanations (4.2, 4.4) | `results/R2`, `results/R4`, `results/R5` |
| RQ1: audit of existing approaches (Table 4) | `results/F4`, `results/H7`, `results/H5` |
| RQ2: twin loss and ablations (Table 5) | `results/H3`, `results/H4`, `results/H5` |
| RQ3: Arabic and mixed text | `results/Y5`, `results/Y6` |
| RQ4: AI-image detectors and leakage (Tables 6–7) | `results/F1`, `results/F3`, `results/F5`, `results/F6`, `results/F10` |
| RQ5: whole-post verdict (Table 8) | `results/H11`, `results/H11/no_oracle`, `results/H11/run_without_photos` |
| Human evaluation, error analysis | `results/T1`, `results/H6` |

Whole-post verdict (GPU for the image-text step only):

```bash
python -m src.multimodal.ai_label --fit
python -m src.multimodal.photo_context --fit
python -m src.multimodal.make_post_twins
python -m src.multimodal.evaluate --stage ocr
python -m src.multimodal.evaluate --stage ai
python -m src.multimodal.evaluate --stage verdict
python -m src.multimodal.evaluate --stage metrics
python -m src.multimodal.evaluate --stage analysis
TWINS_LIBRARY_EXCLUDE=test python -m src.multimodal.evaluate --stage recontext
```

## Layout

```
src/
  data/        loaders for each dataset, cleaning, entities
  copies/      text twin generation and checks
  retrieval/   BM25 + dense index, reranker
  nli/         NLI pair building, fine-tuning, scoring
  verdict/     features, verdict head, twin loss, calibration
  explain/     cited explanations and their faithfulness
  claims/      claim extraction
  translate/   Arabic translation with a name glossary
  vision/      AI-image detectors, image twins, leakage test
  multimodal/  whole-post verdict, post twins, photo context
  eval/        shared metrics, baselines, reports
  demo/        Gradio demonstration
  pipeline.py  check(message, evidence=None, lang=None)
tests/         unit tests (no model downloads)
```

Environment variables that change models or paths start with `TWINS_` (for example
`TWINS_NLI`, `TWINS_VERDICT`, `TWINS_REDDOT`).
