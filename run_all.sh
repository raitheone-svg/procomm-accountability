#!/usr/bin/env bash
# =============================================================================
#  run_all.sh  --  paste-proof, resumable runner for the whole experiment.
#
#  Run it in steps (it tells you what to do next):
#     bash run_all.sh                 # sets up venv, downloads corpus, checks key
#     # ...add your API key to .env when prompted...
#     bash run_all.sh --sample 10     # cheap smoke test
#     bash run_all.sh                 # full run + fill paper (+ PDF if LaTeX present)
#
#  Safe to re-run: it skips the corpus download once data_raw/ is populated.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

# 1) Virtual environment + dependencies -------------------------------------
if [ ! -d .venv ]; then
  echo ">> Creating virtualenv (.venv)"
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
echo ">> Ensuring dependencies"
pip install -q -r requirements.txt

# 2) Corpus (download / top up until we have a usable number) ----------------
CORPUS_COUNT=$(ls -A data_raw 2>/dev/null | grep -Ev '^\.gitkeep$' | wc -l | tr -d ' ')
if [ "${CORPUS_COUNT:-0}" -lt 100 ]; then
  echo ">> Corpus has ${CORPUS_COUNT} docs; downloading/topping up (Wikimedia, CC BY-SA 4.0)"
  echo "   (resumable + rate-limit aware; re-run this script if it's still short)"
  python download_corpus.py || true
else
  echo ">> Corpus has ${CORPUS_COUNT} docs (enough; skipping download)"
fi

# 3) API key present and not the placeholder? --------------------------------
if [ ! -f .env ] || ! grep -E '^[[:space:]]*[A-Z_]*API_KEY=sk-' .env | grep -vq 'xxxx'; then
  echo ""
  echo "!! No usable API key yet. Do this, then re-run:"
  echo "     cp .env.example .env"
  echo "     open -e .env        # paste your real ANTHROPIC_API_KEY, save, close"
  exit 1
fi

# 4) Run the experiment ------------------------------------------------------
if [ "${1:-}" = "--sample" ]; then
  python run_experiment.py --sample "${2:-10}"
  echo ">> Smoke test done. If it looks good, run:  bash run_all.sh"
  exit 0
fi
python run_experiment.py

# 5) Fill the manuscript with the real numbers -------------------------------
python insert_results.py

# 6) Build the PDF if a LaTeX engine is available ----------------------------
if command -v pdflatex >/dev/null 2>&1; then
  echo ">> Building paper/manuscript.pdf"
  ( cd paper && \
    pdflatex -interaction=nonstopmode manuscript.tex >/dev/null && \
    bibtex manuscript >/dev/null && \
    pdflatex -interaction=nonstopmode manuscript.tex >/dev/null && \
    pdflatex -interaction=nonstopmode manuscript.tex >/dev/null )
  echo ">> Done: paper/manuscript.pdf"
else
  echo ">> pdflatex not found - skipped PDF build."
  echo "   The numbers are already written into paper/results_values.tex."
  echo "   Build the PDF either by uploading the paper/ folder to Overleaf,"
  echo "   or install a LaTeX engine:  brew install --cask basictex"
fi
echo ">> All done."
