# Who Is Accountable When the Machine Writes the Post-Mortem?

Reproducible, **GPU-free** experiment and IEEE ProComm manuscript measuring
*accountability* in **human-written** incident post-mortems versus post-mortems
that an LLM regenerates from only the bare incident summary.

No model is trained. Every model output is a single API call at `temperature=0`.

---

## What's here

```
.
├── run_experiment.py        # main pipeline: score human + regenerate/score AI
├── download_corpus.py       # fetch a REAL, openly-licensed corpus into data_raw/
├── compute_kappa.py         # Cohen's kappa: human coder vs LLM grader
├── insert_results.py        # write results into the paper (auto-fills the PDF)
├── requirements.txt
├── .env.example             # copy to .env, add ONE API key
├── data_raw/                # corpus goes here (git-ignored, not redistributed)
├── results/                 # generated CSVs, chart, run log (git-ignored)
└── paper/
    ├── manuscript.tex       # IEEE conference manuscript (reads results_values.tex)
    ├── results_values.tex   # numbers consumed by the paper (auto-generated)
    ├── refs.bib             # bibliography
    ├── IEEEtran.cls/.bst    # IEEE template + style
    ├── results_chart.png    # results figure (auto-updated)
    └── manuscript.pdf       # compiled paper
```

## Quickstart (run on your Mac)

```bash
cd procomm-accountability
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) Get the corpus (genuinely human-written, CC BY-SA 4.0). Needs internet.
python download_corpus.py                 # ~200+ Wikimedia incident reports

# 2) Add ONE API key (Anthropic preferred). Never commit .env.
cp .env.example .env            # then edit .env

# 3) Smoke test on 10 docs, then the full run.
python run_experiment.py --sample 10
python run_experiment.py

# 4) (optional, recommended) Validate the grader against human coding.
#    Hand-code results/human_validation_sample.csv (fill 0/1), then:
python compute_kappa.py

# 5) Insert the real numbers into the paper and rebuild the PDF.
python insert_results.py
cd paper && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript
```

Prefer no API key at all for a dry run? `python run_experiment.py --sample 10 --stub-llm`
uses an offline, deterministic stub (pipeline proof only, **not** for paper numbers).

## Data & licensing (read before running)

The **human-written** baseline matters for this study's validity. The default
corpus is Wikimedia's wikitech incident reports — first-party human documents,
CC BY-SA 4.0. The convenient `icco/postmortems` corpus is **not** a clean human
baseline (its bodies are LLM-expanded); it is available via
`--source icco` for transparency and pilots only. Full provenance, licenses, and
attribution requirements are in [`DATA_SOURCES.md`](DATA_SOURCES.md). The corpus
is fetched at runtime into `data_raw/` and is **not** redistributed in this repo.

## The 7-criterion accountability rubric

(a) explicit timeline · (b) quantified impact · (c) identified root cause ·
(d) blameless language · (e) remediation items **with named owners** ·
(f) detection method stated · (g) prevention / follow-up commitment.

Edit the rubric, grader prompt, and generator prompt at the top of
`run_experiment.py` (Section A) — labeled, commented constants.

## Method (for the paper)

- **Paired design.** Human and AI versions of the same incident are compared
  document-by-document; McNemar's test (scipy) runs on the discordant pairs.
- **Forced-JSON grading.** The grader returns scores via Anthropic tool-use /
  OpenAI function-calling against a fixed schema — no free-form prose.
- **The generator never sees the rubric**, so it can't "teach to the test."
- **Determinism:** `temperature=0`, fixed seeds, every call logged with model +
  timestamp in `results/run_log.jsonl`.

## License

Code: MIT (see [`LICENSE`](LICENSE)). The corpus and the manuscript's cited data
retain their own upstream licenses — see `DATA_SOURCES.md`.
