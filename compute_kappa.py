#!/usr/bin/env python3
# =============================================================================
#  compute_kappa.py
# -----------------------------------------------------------------------------
#  Computes Cohen's kappa (inter-rater reliability) between:
#    * a HUMAN coder's hand-coded scores  (results/human_validation_sample.csv,
#      after you fill in the blank 0/1 columns), and
#    * the LLM grader's scores on the SAME documents' HUMAN variant
#      (results/per_document_scores.csv).
#
#  This validates that the LLM grader agrees with a human well enough to trust
#  the main result. kappa >= 0.6 is typically "substantial" agreement.
#
#  Usage:
#    1. Open results/human_validation_sample.csv and fill each criterion column
#       with 0 (fail) or 1 (pass) for each document.
#    2. Run:  python compute_kappa.py
# =============================================================================

from pathlib import Path
import json
import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score

# Keep the criterion list in sync with run_experiment.py (single source of truth).
from run_experiment import CRITERIA, RESULTS_DIR, RUBRIC

SAMPLE_PATH = RESULTS_DIR / "human_validation_sample.csv"
SCORES_PATH = RESULTS_DIR / "per_document_scores.csv"


def main() -> int:
    if not SAMPLE_PATH.exists() or not SCORES_PATH.exists():
        print("Run run_experiment.py first (and hand-code the validation sample).",
              file=sys.stderr)
        return 1

    human = pd.read_csv(SAMPLE_PATH)
    llm = pd.read_csv(SCORES_PATH)
    llm = llm[llm.variant == "human"].set_index("id")

    # Drop rows the coder hasn't filled in yet.
    human = human.dropna(subset=CRITERIA, how="any")
    if human.empty:
        print("No hand-coded rows found. Fill in the 0/1 columns in\n"
              f"  {SAMPLE_PATH}\nthen re-run.", file=sys.stderr)
        return 1
    human = human.set_index("id")

    common = human.index.intersection(llm.index)
    print(f"Comparing {len(common)} hand-coded document(s) across {len(CRITERIA)} criteria.\n")

    # Pool all (doc, criterion) decisions for an overall kappa, and also per-criterion.
    pooled_h, pooled_l = [], []
    print(f"{'Criterion':<32} {'kappa':>8}")
    print("-" * 42)
    for key in CRITERIA:
        h = human.loc[common, key].astype(int).tolist()
        l = llm.loc[common, key].astype(int).tolist()
        pooled_h += h
        pooled_l += l
        try:
            k = cohen_kappa_score(h, l)
            kstr = f"{k:>8.3f}"
        except Exception:
            kstr = "     n/a"  # degenerate (e.g. all one class)
        print(f"{RUBRIC[key]['label']:<32} {kstr}")

    import numpy as np
    ph = np.array(pooled_h)
    pl = np.array(pooled_l)
    overall = cohen_kappa_score(ph, pl)
    pct_agreement = float((ph == pl).mean())

    # Bootstrap 95% CI for kappa (resample the pooled decisions with replacement).
    rng = np.random.default_rng(20270101)
    boots = []
    n = len(ph)
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        try:
            boots.append(cohen_kappa_score(ph[idx], pl[idx]))
        except Exception:
            pass
    ci_low, ci_high = (float(np.percentile(boots, 2.5)),
                       float(np.percentile(boots, 97.5))) if boots else (float("nan"),) * 2

    print("-" * 42)
    print(f"{'OVERALL (pooled)':<32} {overall:>8.3f}")
    print(f"\nCohen's kappa (human coder vs LLM grader): {overall:.3f}")
    print(f"95% CI (bootstrap): [{ci_low:.3f}, {ci_high:.3f}]")
    print(f"Raw percent agreement: {pct_agreement * 100:.1f}%")
    print(f"Decisions compared: {n} ({len(common)} docs x {len(CRITERIA)} criteria), 1 human coder")

    # Persist for insert_results.py (fills \resKappa in the manuscript).
    (RESULTS_DIR / "kappa.json").write_text(json.dumps({
        "overall": float(overall),
        "pct_agreement": pct_agreement,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_decisions": int(n),
        "n_docs": int(len(common)),
    }), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
