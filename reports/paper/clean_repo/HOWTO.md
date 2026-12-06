# Building the anonymous repository for paper review

`make_clean_repo.py` copies the code, data, twins and results the paper needs into a new folder,
leaves out course material (CLAUDE.md, notes, reports, notebooks, docs, tracker, admin result
folders) and rewrites text files: project name (env prefix becomes `TWINS_`), author names
(-> Author A-D), personal W&B links, internal task IDs in comments, CLAUDE.md references.
`clean_repo_README.md` becomes the new README.

```bash
python reports/paper/clean_repo/make_clean_repo.py . ../one-change-twins
cd ../one-change-twins && python -m pytest -q
```

Kept on purpose: Hugging Face model IDs (`RathiAbeth/twincheck-*`), because the code downloads
from them; result-folder IDs (R1, H4, F10, ...), explained in the new README. Not included: the
LFS ViT-B/16 checkpoint (retrainable). Re-run the script after any change to the main repository.
