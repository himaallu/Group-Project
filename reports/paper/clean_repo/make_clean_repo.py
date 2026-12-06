"""Build an anonymous, course-free copy of the repository for paper review.

Copies the tracked files that the paper needs (code, tests, processed data,
features, models, results), leaves out course material (CLAUDE.md, notes,
reports, notebooks, docs, the task tracker), and rewrites text files:
  - the project name and its environment-variable prefix,
  - author names (-> Author A-D) and personal W&B links,
  - internal task IDs in docstrings and comments,
  - references to CLAUDE.md.
Hugging Face model IDs (RathiAbeth/twincheck-*) are kept because the code
downloads from them; they are reported, not hidden.

Usage: python make_clean_repo.py SRC_REPO DEST_DIR
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

SRC, DEST = Path(sys.argv[1]), Path(sys.argv[2])

EXCLUDE = re.compile(r"^(CLAUDE\.md|README\.md|notes/|research_notes/|reports/|notebooks/|docs/|references\.bib|R\d-|TwinCheck|results/(H1|R7|R8|R9|R10|R11)/|\.gitattributes$|models/F5/.*\.pt$)|__pycache__/|\.pyc$")
TEXT_EXT = {".py", ".md", ".sh", ".txt", ".ini", ".cfg", ".toml", ".json", ".csv", ".yml", ".yaml", ".jsonl"}
RENAME = {
    "results/H4/handcheck_himasri.csv": "results/H4/handcheck_rater_a.csv",
    "results/H4/handcheck_feba.csv": "results/H4/handcheck_rater_b.csv",
    "tests/demo/test_r6.py": "tests/demo/test_demo_app.py",
    "tests/demo/test_r10.py": "tests/demo/test_demo_twins.py",
    "tests/explain/test_r5.py": "tests/explain/test_explain.py",
}
AUTHORS = {"himasri": "Author A", "feba": "Author B", "youssef": "Author C", "rathi": "Author D"}
HF_ID = re.compile(r"RathiAbeth/twincheck-[a-z0-9-]+")
TASK = r"(?:[RHYFT]\d{1,2})"


def clean(text: str, is_code_text: bool) -> str:
    # protect functional Hugging Face IDs
    keep = {}
    def hold(m):
        key = f"\x00HF{len(keep)}\x00"
        keep[key] = m.group(0)
        return key
    text = HF_ID.sub(hold, text)
    # personal W&B run links -> neutral
    text = re.sub(r"https?://[^\s\"')]*wandb[^\s\"')]*", "W&B run log", text)
    text = re.sub(r"https?://forge\.coreweave\.com[^\s\"')]*", "W&B run log", text)
    # file renames referenced in text
    for a, b in RENAME.items():
        text = text.replace(Path(a).name, Path(b).name)
    # course traces, notes and notebooks (notebooks are not part of the review copy)
    text = re.sub(r"; student project\)", ")", text)
    text = re.sub(r"\s*\(MAAI90[12]\)", "", text)
    text = re.sub(r"\s*\(from [^()]*notes/[^()]*\)", "", text)
    text = re.sub(r"notebook `notebooks/[^`]+`", "a Colab notebook", text)
    text = re.sub(r"`notebooks/[^`]+`", "a Colab notebook", text)
    text = re.sub(r"\(?notebooks/[A-Za-z0-9_*.-]+\.ipynb\)?", "Colab notebooks", text)
    text = re.sub(r"\s*#\s*owner of the Hugging Face copies of our models", "  # Hugging Face account that hosts the trained models", text)
    # project name
    subs = [
        (r"TwinCheck: (src/\w+) package\.", r"\1 package."),
        (r"TwinCheck source package\.", "Source package."),
        (r"the TwinCheck shared (record )?format", "the shared record format"),
        (r"TwinCheck shared (record )?format", "shared record format"),
        (r'title="TwinCheck"', 'title="Fact-checking demo"'),
        (r'"# TwinCheck\\n', r'"# Evidence-grounded fact-checking\\n'),
        (r"TwinCheck demo cards", "Fact-checking demo cards"),
        (r"TwinCheck demo", "Fact-checking demo"),
        (r"TwinCheck student project", "research"),
        (r"stable TwinCheck id", "stable record id"),
        (r"fine-tuned TwinCheck NLI model", "fine-tuned NLI model"),
        (r"weak TwinCheck pairs", "weak NLI pairs"),
        (r"All TwinCheck evaluation metrics", "All evaluation metrics"),
        (r"the TwinCheck data scripts", "the data scripts"),
        (r"any TwinCheck dataset", "any dataset"),
        (r"TwinCheck end-to-end pipeline", "End-to-end pipeline"),
        (r"the vision side of TwinCheck", "the image experiments"),
        (r"the TwinCheck Gradio app", "the Gradio app"),
        (r"TwinCheck data files", "data files"),
        (r"TwinCheck label map", "Label map"),
        (r"^# TwinCheck — ", "# "),
        (r"TwinCheck: reproduce the project", "Reproduce the experiments"),
        (r"TwinCheck[ :—-]*", ""),
        (r"TWINCHECK_", "TWINS_"),
        (r"twincheck-data-download", "research-data-download"),
        (r"\btwincheck\b", "one-change-twins"),
    ]
    for a, b in subs:
        text = re.sub(a, b, text, flags=re.M)
    # author names
    text = re.sub(r"\s*\((?:Rathi|Himasri|Youssef|Feba)\b[^()\n]*\)", "", text)
    text = re.sub(r"\b(?:Rathi|Himasri|Youssef|Feba)'s\b", "the", text)
    text = re.sub(r"(?im)^\s*#?\s*Owner:.*$\n?", "", text)
    for name, label in AUTHORS.items():
        text = re.sub(rf"\b{name.capitalize()}\b", label, text)
        text = re.sub(rf"\b{name}\b", label.lower().replace(" ", "_"), text)
    text = text.replace("Ann Joshy", "").replace("Devadhas", "").replace("Hajri", "").replace("Allu", "")
    if is_code_text:
        # task IDs in docstrings / comments, CLAUDE.md references
        text = re.sub(rf"\s*\((?:task |tasks )?{TASK}\b[^()\n]*\)", "", text)
        text = re.sub(r"\s*\(CLAUDE\.md[^()\n]*\)", "", text)
        text = text.replace("CLAUDE.md", "README.md")
    for key, val in keep.items():
        text = text.replace(key, val)
    return text


files = [f for f in subprocess.run(["git", "-C", str(SRC), "ls-files", "-z"], capture_output=True, text=True, check=True).stdout.split("\0") if f]
if DEST.exists():
    shutil.rmtree(DEST)
n_text = 0
for rel in files:
    if EXCLUDE.match(rel):
        continue
    src = SRC / rel
    out = DEST / RENAME.get(rel, rel)
    out.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix in TEXT_EXT and src.stat().st_size < 60_000_000:
        try:
            text = src.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            shutil.copy2(src, out)
            continue
        code_like = src.suffix in {".py", ".md", ".sh", ".txt", ".ini", ".cfg", ".toml", ".yml", ".yaml"}
        if src.suffix == ".csv":
            # comment lines at the top of a CSV are prose: clean them like code comments
            text = "".join(clean(line, line.startswith("#")) for line in text.splitlines(keepends=True))
            text = re.sub(r"(?m)^# (.*?)\(owner: [^)]*\)", r"# \1", text)
            text = re.sub(r"\s*\(owner: [^)]*\)", "", text)
            out.write_text(text, encoding="utf-8")
        else:
            out.write_text(clean(text, code_like), encoding="utf-8")
        n_text += 1
    else:
        shutil.copy2(src, out)
print(f"copied into {DEST}; cleaned {n_text} text files")

# final exact fixes
FIXES = {
    "data/label_map.csv": [("# Label map . Columns", "# Label map. Columns")],
    "models/F5/README.md": [("- Stored with Git LFS (343 MB). Run `git lfs pull` after cloning.",
                             "- Not included here (343 MB): retrain with `python -m src.vision.train_detector --arch vit_b16 --seed 42` (see `run_all.sh`).")],
    "run_all.sh": [("Arabic data needs manual raw downloads; see notes/Y1.md. Its outputs are in git.",
                    "Arabic data needs manual raw downloads (see data/README.md). Its outputs are in git.")],
}
for rel, pairs in FIXES.items():
    f = DEST / rel
    t = f.read_text(encoding="utf-8")
    for a, b in pairs:
        t = t.replace(a, b)
    f.write_text(t, encoding="utf-8")
README_SRC = Path(__file__).with_name("clean_repo_README.md")
if README_SRC.exists():
    shutil.copy2(README_SRC, DEST / "README.md")
print("final fixes applied")
