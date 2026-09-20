#!/usr/bin/env python3
"""Lightweight checkpoint validator for a completed `run_analysis.py` output directory."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import pandas as pd

EXPECTED = {
    "final_n": 359,
    "misclassified": 33,
    "cl_wtp": {
        "Ahi highest grade": 12.585,
        "Ahi medium grade": 6.306,
        "Ahi cooking grade": 3.707,
        "Ono": -2.366,
        "Hawaiʻi (local)": 10.151,
        "Fresh (never frozen)": 6.018,
        "Sustainable": 10.816,
    },
    "mxl_wtp": {
        "Hawaiʻi (local)": 10.18,
        "Fresh (never frozen)": 6.30,
        "Sustainable": 10.35,
    },
    "lcm_bic": {2: 3895.9, 3: 3891.0, 4: 3900.3},
    "interaction": {"wald3": 6.2175, "p3": 0.1015, "wald4": 6.2250, "p4": 0.1830, "bundle_pair": 26.6071, "bundle_full": 26.5308},
    "weighting": {"n": 356, "ess": 249.7617, "local": 10.0577, "sust": 8.2519, "fresh": 5.5128},
}

def close(a,b,tol):
    return math.isfinite(float(a)) and abs(float(a)-float(b)) <= tol

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("output_dir")
    args=ap.parse_args()
    p=Path(args.output_dir)
    failures=[]

    flow=json.load(open(p/"sample_flow.json"))
    if int(flow["final_n"]) != EXPECTED["final_n"]: failures.append(f"final_n={flow['final_n']}")
    audit=json.load(open(p/"choice_reconstruction_audit.json"))
    got=audit.get("n_price_only_misclassified_tasks_final_sample", audit.get("price_only_misclassified_tasks_final_sample"))
    if int(got) != EXPECTED["misclassified"]: failures.append(f"misclassified={got}")

    t2=pd.read_csv(p/"Table_2_conditional_logit.csv")
    for label,exp in EXPECTED["cl_wtp"].items():
        got=float(t2.loc[t2.Attribute==label,"WTP"].iloc[0])
        if not close(got,exp,0.02): failures.append(f"CL {label}: {got}")

    t3=pd.read_csv(p/"Table_3_panel_mixed_logit.csv")
    for label,exp in EXPECTED["mxl_wtp"].items():
        got=float(t3.loc[t3.Attribute==label,"WTP"].iloc[0])
        if not close(got,exp,0.03): failures.append(f"MXL {label}: {got}")

    a3=pd.read_csv(p/"Appendix_A3_LCM_fit.csv")
    for c,exp in EXPECTED["lcm_bic"].items():
        got=float(a3.loc[a3.Classes==c,"BIC"].iloc[0])
        if not close(got,exp,0.2): failures.append(f"LCM {c}-class BIC: {got}")


    inter=json.load(open(p/"Appendix_A5_interactions_summary.json"))
    ie=EXPECTED["interaction"]
    for key,exp,tol in [("wald_chi2_3",ie["wald3"],0.01),("wald_p",ie["p3"],0.002),("wald_chi2_4",ie["wald4"],0.01),("wald4_p",ie["p4"],0.002),("all_three_wtp",ie["bundle_pair"],0.02),("all_three_wtp_full_factorial",ie["bundle_full"],0.02)]:
        got=float(inter[key])
        if not close(got,exp,tol): failures.append(f"interaction {key}: {got}")

    a6=pd.read_csv(p/"Appendix_A6_weighting_sensitivity.csv")
    wd=json.load(open(p/"Appendix_A6_weighting_diagnostics.json"))
    we=EXPECTED["weighting"]
    if int(wd["n_weighted"]) != we["n"]: failures.append(f"weighting n={wd['n_weighted']}")
    if not close(wd["effective_sample_size"],we["ess"],0.05): failures.append(f"weighting ESS={wd['effective_sample_size']}")
    for a,exp in [("local",we["local"]),("sust",we["sust"]),("fresh",we["fresh"])]:
        got=float(a6.loc[a6.attribute==a,"weighted_n356_wtp"].iloc[0])
        if not close(got,exp,0.03): failures.append(f"weighted {a}: {got}")

    t5=pd.read_csv(p/"Table_5_latent_classes.csv")
    shares=[]
    for col in [c for c in t5.columns if c.endswith("_share")]: shares.append(float(t5[col].dropna().iloc[0]))
    shares=sorted(shares, reverse=True)
    if len(shares)!=2 or not close(shares[0],0.563,0.003) or not close(shares[1],0.437,0.003):
        failures.append(f"2-class shares={shares}")

    if failures:
        print("CHECK FAILED")
        for f in failures: print(" -",f)
        raise SystemExit(1)
    print("CHECK PASSED: outputs match final manuscript checkpoints.")

if __name__ == "__main__": main()
