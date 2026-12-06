# data/

Data is shared through git (there is no shared Drive). Pull the branch that produced a
file, or `main` once its PR is merged.

| Path | Contents | Owner | In git? |
|---|---|---|---|
| `data/raw/` | original downloads (never edited) | Author D, Author C, Author B | no: rebuild with `src/data/download_*.py` |
| `data/processed/{en,ar,vision}/` | cleaned data in the shared record format (`*_{train,val,test}.jsonl`) | Author D (en), Author C (ar), Author B (vision) | yes |
| `data/copies/{en,ar,vision}/` | twins (`_P _A _M _B _C _V`), `sources.csv` | Author D, Author C, Author B | yes |
| `data/nli/` | NLI training pairs + `gold_val.jsonl` | Author D, Author A, Author C | yes |
| `data/claims/` | claim-extraction gold (`gold.jsonl`) | Author C | yes |
| `data/label_map.csv` | site label → supported / contradicted / unverified | Author D (+ Author C for Arabic) | yes |

GitHub refuses single files over 100 MB: split large files or track them with Git LFS.

Check a file against the shared format:

```bash
python -m src.eval.loaders --check data/processed/en/multifc_train.jsonl
```
