#!/usr/bin/env python3
# =============================================================================
#  insert_results.py
# -----------------------------------------------------------------------------
#  Reads the experiment outputs in ./results/ and writes paper/results_values.tex
#  with the real numbers, so the manuscript fills in automatically (it \input's
#  that file). Also copies the real results chart into paper/.
#
#  Run AFTER run_experiment.py (and, for Cohen's kappa, compute_kappa.py):
#     python insert_results.py
#     cd paper && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript
#
#  Stdlib-only (csv/json/shutil) so it needs no pip install.
# =============================================================================

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"
VALUES_TEX = PAPER / "results_values.tex"

# criterion key -> macro suffix used in results_values.tex / manuscript.tex
SUFFIX = {
    "explicit_timeline": "Timeline",
    "quantified_impact": "Impact",
    "root_cause": "RootCause",
    "blameless_language": "Blameless",
    "remediation_named_owners": "Owners",
    "detection_method": "Detection",
    "prevention_followup": "Prevention",
}


def pct(x: float) -> str:
    return f"{round(x * 100)}\\%"


def signed_pp(delta: float) -> str:
    v = round(delta * 100)
    sign = "$-$" if v < 0 else "$+$"
    return f"{sign}{abs(v)}"


def fmt_p(p: float) -> str:
    if p < 0.001:
        return r"\ensuremath{<}0.001"
    return f"{p:.3f}"


def kappa_band(k: float) -> str:
    # Landis & Koch (1977) bands.
    if k < 0.0:
        return "poor"
    if k < 0.21:
        return "slight"
    if k < 0.41:
        return "fair"
    if k < 0.61:
        return "moderate"
    if k < 0.81:
        return "substantial"
    return "almost perfect"


def main() -> int:
    summary_csv = RESULTS / "summary_human_vs_ai.csv"
    scores_csv = RESULTS / "per_document_scores.csv"
    if not summary_csv.exists() or not scores_csv.exists():
        print("Missing results CSVs. Run run_experiment.py first.", file=sys.stderr)
        return 1

    rows = list(csv.DictReader(open(summary_csv, encoding="utf-8")))

    # Start from the FULL set of placeholder defaults so that every macro the
    # manuscript references is always defined -- even values this run can't
    # compute (e.g. kappa before compute_kappa.py). Missing macros would make
    # LaTeX fail with "Undefined control sequence", so completeness matters.
    macros: dict[str, str] = {
        "resN": r"\TBD{N}", "resModel": r"\TBD{model}", "resProvider": r"\TBD{provider}",
        "resHumanMean": r"\TBD{X.X}", "resHumanPct": r"\TBD{XX.X}",
        "resAIMean": r"\TBD{Y.Y}", "resAIPct": r"\TBD{YY.Y}",
        "resGapName": r"\TBD{criterion}", "resGapHuman": r"\TBD{XX\%}",
        "resGapAI": r"\TBD{YY\%}", "resGapP": r"\TBD{0.00X}",
        "resKappa": r"\TBD{0.XX}", "resKappaBand": r"\TBD{substantial}",
    }
    for suf in SUFFIX.values():
        macros[f"resHuman{suf}"] = r"\TBD{XX\%}"
        macros[f"resAI{suf}"] = r"\TBD{XX\%}"
        macros[f"resDelta{suf}"] = r"\TBD{$\pm$XX}"
        macros[f"resP{suf}"] = r"\TBD{0.00X}"

    # Per-criterion macros + find the largest human-minus-AI gap.
    gap_best = None
    for r in rows:
        key = r["criterion"]
        suf = SUFFIX.get(key)
        if not suf:
            continue
        h = float(r["human_pass_rate"])
        a = float(r["ai_pass_rate"])
        p = float(r["mcnemar_p_value"])
        macros[f"resHuman{suf}"] = pct(h)
        macros[f"resAI{suf}"] = pct(a)
        macros[f"resDelta{suf}"] = signed_pp(float(r["delta_ai_minus_human"]))
        macros[f"resP{suf}"] = fmt_p(p)
        gap = h - a
        if gap_best is None or gap > gap_best[0]:
            gap_best = (gap, r["label"], pct(h), pct(a), fmt_p(p))

    # Overall means from the per-document scores.
    h_tot = h_n = a_tot = a_n = 0
    for r in csv.DictReader(open(scores_csv, encoding="utf-8")):
        np_ = int(r["n_pass"])
        if r["variant"] == "human":
            h_tot += np_; h_n += 1
        elif r["variant"] == "ai":
            a_tot += np_; a_n += 1
    h_mean = h_tot / h_n if h_n else 0.0
    a_mean = a_tot / a_n if a_n else 0.0
    macros["resHumanMean"] = f"{h_mean:.1f}"
    macros["resHumanPct"] = f"{h_mean / 7 * 100:.1f}"
    macros["resAIMean"] = f"{a_mean:.1f}"
    macros["resAIPct"] = f"{a_mean / 7 * 100:.1f}"
    macros["resN"] = str(h_n)

    # Largest gap.
    if gap_best:
        _, label, gh, ga, gp = gap_best
        macros["resGapName"] = label.lower()
        macros["resGapHuman"] = gh
        macros["resGapAI"] = ga
        macros["resGapP"] = gp

    # Provider/model from the run log (last line).
    run_log = RESULTS / "run_log.jsonl"
    if run_log.exists():
        last = None
        for line in open(run_log, encoding="utf-8"):
            line = line.strip()
            if line:
                last = line
        if last:
            rec = json.loads(last)
            macros["resProvider"] = str(rec.get("provider", ""))
            macros["resModel"] = str(rec.get("model", "")).replace("_", "\\_")

    # Cohen's kappa (optional; written by compute_kappa.py).
    kappa_json = RESULTS / "kappa.json"
    if kappa_json.exists():
        k = json.load(open(kappa_json, encoding="utf-8")).get("overall")
        if k is not None:
            macros["resKappa"] = f"{k:.2f}"
            macros["resKappaBand"] = kappa_band(float(k))

    # Write results_values.tex (real values; no \TBD -> nothing renders red).
    lines = [
        "% Auto-generated by insert_results.py -- do not edit by hand.",
        "% Real experimental values; regenerate by re-running the experiment.",
        "",
    ]
    for name, val in macros.items():
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    VALUES_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {VALUES_TEX.relative_to(ROOT)} with {len(macros)} values.")

    # Refresh the figure if the real chart exists.
    chart = RESULTS / "summary_bar_chart.png"
    if chart.exists():
        shutil.copyfile(chart, PAPER / "results_chart.png")
        print("Updated paper/results_chart.png from results/summary_bar_chart.png")

    print("\nNow rebuild the PDF:")
    print("  cd paper && pdflatex manuscript && bibtex manuscript && "
          "pdflatex manuscript && pdflatex manuscript")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
