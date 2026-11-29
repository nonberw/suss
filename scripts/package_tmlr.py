"""Double-blind TMLR package: submission/tmlr/main_tmlr.pdf and an anonymized supplementary archive
submission/tmlr/supplement_anonymized.zip (code, tests, pre-registrations, deviations log, result summaries).
Only files tracked by git go in; release tooling that names the author is left out; every text file is scrubbed and
the archive is checked for any remaining identifier before it is written."""
import io
import os
import re
import shutil
import subprocess
import zipfile

OUT = "submission/tmlr"
KEEP_PREFIXES = ("suss/", "scripts/", "tests/", "results/")
KEEP_FILES = ("PREREGISTRATION.md", "PREREGISTRATION_2.md", "docs/DEVIATIONS.md", "docs/LITERATURE.md",
              "requirements.txt", "requirements-lock.txt", "ruff.toml")
DROP = ("scripts/ops/", "scripts/arxiv_meta.py", "scripts/upload_hf.py", "scripts/build_notebook.py", "scripts/pack_models.py",
        "scripts/package.sh", "scripts/package_tmlr.py", "scripts/export_demo.py", "scripts/make_web_figures.py", "tests/test_demo.py",
        "tests/demo_check.js")
SCRUB = [
    (r"https?://(?:www\.)?github\.com/[^\s)\]>'\"`]*", "[anonymized URL]"),
    (r"https?://[a-z0-9-]+\.github\.io/[^\s)\]>'\"`]*", "[anonymized URL]"),
    (r"https?://(?:www\.)?huggingface\.co/[^\s)\]>'\"`]*", "[anonymized URL]"),
    (r"(?:https?://)?(?:doi\.org/)?10\.5281/zenodo\.\d+", "[anonymized DOI]"),
    (r"zenodo\.\d+", "[anonymized]"),
    (r"prereg2?-[0-9a-f]{7}", "prereg-[withheld]"),
    (r"\b(?:d134c5a|94b6cf8)\b", "[withheld]"),
    (r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s]+", "<home>"),
    (r"(?i)nonberew|nonberw|anuar|zhambakin|timur|nejm873[^\s]*", "anonymous"),
]
CHECK = re.compile(r"(?i)nonberw|nonberew|anuar|zhambakin|timur|nejm873|github\.com/|github\.io|huggingface\.co/|zenodo\.\d|d134c5a|94b6cf8")
README = """# Supplementary material (anonymized for double-blind review)

Code, tests, both pre-registrations, the deviations log and the result summaries behind every number in the paper.

- `PREREGISTRATION.md`: hypotheses, metrics, seeds and tests, committed before the main experiments.
- `PREREGISTRATION_2.md`: the confirmatory tests of the key-value account (Section 8, Appendix E), committed and pushed
  before those analyses ran.
- `docs/DEVIATIONS.md`: every change after the pre-registration, dated.
- `results/summary.json`, `results/SUMMARY.md`, `results/confirm/`: the numbers; `paper/numbers.tex` in the paper is
  generated from them by `scripts/make_numbers.py`.
- `suss/`, `scripts/`, `tests/`: model, exact estimators, MuJoCo systems, training, evaluation and analyses.

Reproduce: `pip install -r requirements.txt`, `python -m pytest -q tests`, `bash scripts/run_all.sh` (about a day on one
4 GB GPU). The identifiers of the pre-registration commits, the public repository with its full git history and the
trained checkpoints are withheld for review and will be released with the camera-ready version.
"""
LICENSE = "MIT License\n\nCopyright (c) 2026 Anonymous authors\n\n" + open("LICENSE", encoding="utf-8").read().split("\n\n", 2)[2]


def scrub(text):
    for a, b in SCRUB:
        text = re.sub(a, b, text)
    return text


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n")
    files = [f for f in tracked if f and (f.startswith(KEEP_PREFIXES) or f in KEEP_FILES) and not f.startswith(DROP)]
    bad, n_text = [], 0
    path = f"{OUT}/supplement_anonymized.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            raw = open(f, "rb").read()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                if CHECK.search(raw.decode("latin-1")):
                    bad.append(f)
                z.writestr(f, raw)
                continue
            text = scrub(text)
            n_text += 1
            if CHECK.search(text):
                bad.append(f)
            z.writestr(f, text)
        z.writestr("README.md", README)
        z.writestr("LICENSE", LICENSE)
    assert not bad, f"identifiers left in: {bad}"
    shutil.copy("paper/main_tmlr.pdf", f"{OUT}/main_tmlr.pdf")
    print(f"{len(files)} files ({n_text} text, scrubbed) -> {path}, {os.path.getsize(path) / 1e6:.2f} MB")
