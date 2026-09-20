#!/usr/bin/env python3
"""Run Appendix A.6 post-stratification weighting from analysis-stage CSVs.

This is a fast standalone wrapper around the same function called by
`run_analysis.py`. It is useful when the reconstructed analytical files already
exist and the user does not want to rerun the slower MXL/LCM stages.

Example
-------
python code/run_weighting_sensitivity.py \
  --demographics outputs/analytical_sample_demographics.csv \
  --choices outputs/choice_long_analytical_sample.csv \
  --out outputs
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd

from analysis_lib import fit_cl, population_weighting_sensitivity, jsonable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demographics", required=True)
    ap.add_argument("--choices", required=True)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    demo = pd.read_csv(args.demographics)
    choices = pd.read_csv(args.choices)
    choices["resp_id"] = choices["resp_id"].astype(str)
    demo["resp_id"] = demo["resp_id"].astype(str)

    full_fit = fit_cl(choices)
    rows, diagnostics = population_weighting_sensitivity(choices, demo, full_fit)
    pd.DataFrame(rows).to_csv(out / "Appendix_A6_weighting_sensitivity.csv", index=False)
    with open(out / "Appendix_A6_weighting_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(jsonable(diagnostics), f, indent=2)

    focal = {r["attribute"]: r["weighted_n356_wtp"] for r in rows}
    print("Appendix A.6 weighting sensitivity complete.")
    print(f"Weighted N = {diagnostics['n_weighted']}; effective sample size = {diagnostics['effective_sample_size']:.1f}")
    print("Weighted WTP ($/lb):", {a: round(focal[a], 2) for a in ["local", "sust", "fresh"]})


if __name__ == "__main__":
    main()
