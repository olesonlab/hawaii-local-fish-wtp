#!/usr/bin/env python3
"""Reproduce the final manuscript analysis from the raw Qualtrics XLSX + final QSF.

Example
-------
python run_analysis.py \
  --responses "Hawaii+Local+Fish+Preference+Survey+-+Copy_April+15,+2026_12.57.xlsx" \
  --qsf "Hawaii_Local_Fish_Preference_Survey_-_Copy (1).qsf" \
  --out outputs
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_lib import (
    ATTRS, WTP_ATTRS, FOCAL_ATTRS, MAIN_CAMPAIGN,
    parse_final_qsf, load_qualtrics_xlsx, reconstruct_choices,
    make_analytical_sample, scrub_pii, make_group_variables,
    fit_cl, wtp_difference_test, fit_mxl, fit_lcm_candidates,
    subgroup_analysis, optout_sensitivity, local_fishery_table,
    interaction_robustness, population_weighting_sensitivity, jsonable,
)


def write_main_tables(out, cl, mxl, lcm, subgroup_fits):
    # Table 2
    names = ["Status quo (SQ)", "Price", "Ahi highest grade", "Ahi medium grade", "Ahi cooking grade", "Ono", "Hawaiʻi (local)", "Fresh (never frozen)", "Sustainable"]
    rows = []
    for i, a in enumerate(ATTRS):
        rows.append({"Attribute": names[i], "Coef": cl["beta"][i], "SE": cl["se"][i], "p": cl["p"][i], "WTP": np.nan if a in ("SQ", "price") else cl["wtp"][a]["wtp"]})
    pd.DataFrame(rows).to_csv(out / "Table_2_conditional_logit.csv", index=False)

    # Table 3 report order: price, species..., local/fresh/sust, SQ mean/SD is more convenient for manuscript comparison
    est = mxl["estimates_report_order"]
    se = mxl["se_report_order"]; p = mxl["p_report_order"]
    labels = ["Status quo (mean)", "Status quo (SD)", "Price", "Ahi highest grade", "Ahi medium grade", "Ahi cooking grade", "Ono", "Hawaiʻi (local)", "Fresh (never frozen)", "Sustainable"]
    wtp = [np.nan, np.nan, np.nan] + [mxl["wtp"][a] for a in WTP_ATTRS]
    pd.DataFrame({"Attribute": labels, "Estimate": est, "SE": se, "p": p, "WTP": wtp}).to_csv(out / "Table_3_panel_mixed_logit.csv", index=False)

    # Table 4 gender WTP
    gender = []
    for group in ["Full sample", "Female", "Male"]:
        r = {"Group": group}
        for a in WTP_ATTRS: r[a] = subgroup_fits[group]["wtp"][a]["wtp"]
        gender.append(r)
    pd.DataFrame(gender).to_csv(out / "Table_4_gender_WTP.csv", index=False)

    # Table 5 selected LCM
    lrows = []
    for a in ATTRS:
        row = {"Attribute": a}
        for i, c in enumerate(lcm["classes"], 1):
            j = ATTRS.index(a)
            row[f"class{i}_label"] = c["label"]
            row[f"class{i}_share"] = c["share"]
            row[f"class{i}_coef"] = c["beta"][j]
            row[f"class{i}_se"] = c["se"][j]
            row[f"class{i}_p"] = c["p"][j]
            row[f"class{i}_WTP"] = np.nan if a in ("SQ", "price") else c["wtp"][a]
        lrows.append(row)
    pd.DataFrame(lrows).to_csv(out / "Table_5_latent_classes.csv", index=False)


def make_figures(out, cl, subgroup_fits, diffs):
    order = ["local", "sust", "fresh", "ahi_high", "ahi_med", "ahi_cook", "ono"]
    labels = [
        "Local origin\n(vs. imported)", "Sustainability label\n(vs. unlabeled)", "Never frozen\n(vs. previously frozen)",
        "ʻAhi (highest grade)\n(vs. Mahimahi)", "ʻAhi (medium grade)\n(vs. Mahimahi)", "ʻAhi (cooking grade)\n(vs. Mahimahi)", "Ono\n(vs. Mahimahi)",
    ]
    y = np.arange(len(order)); w = np.array([cl["wtp"][a]["wtp"] for a in order]); lo = np.array([cl["wtp"][a]["ci_lo"] for a in order]); hi = np.array([cl["wtp"][a]["ci_hi"] for a in order])
    fig, ax = plt.subplots(figsize=(8, 5)); colors = ["#2980b9" if v >= 0 else "#c0392b" for v in w]
    ax.barh(y, w, xerr=[w-lo, hi-w], color=colors, capsize=3, edgecolor="white", height=.6, error_kw={"linewidth":1})
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9); ax.invert_yaxis(); ax.axvline(0,color="black",lw=.6); ax.set_xlabel("Marginal stated WTP ($/lb)")
    ax.set_title("Conditional Logit Stated Willingness-to-Pay Estimates (95% CI)", fontweight="bold")
    for i,v in enumerate(w):
        ax.text((hi[i]+.7) if v>=0 else (lo[i]-.25), i, f"${v:.2f}" if v>=0 else f"−${abs(v):.2f}", va="center", ha="left" if v>=0 else "right", fontsize=8)
    ax.spines[["top","right"]].set_visible(False); fig.tight_layout(); fig.savefig(out/"Figure_1.png", dpi=600, bbox_inches="tight"); fig.savefig(out/"Figure_1.tiff", dpi=600, bbox_inches="tight"); fig.savefig(out/"Figure_1.eps", bbox_inches="tight"); plt.close(fig)

    attrs_show = ["local","sust","fresh"]; titles={"local":"Local origin","sust":"Sustainability","fresh":"Freshness"}; cols={"local":"#2980b9","sust":"#27ae60","fresh":"#e67e22"}
    gorder=["Full sample","Young (<=34)","Adult (>34)","Female","Male","Lower-income analysis group","Higher-income analysis group","Fish for food","Non-fishing"]
    glabel=["Full sample","Young (≤34)","Adult (>34)","Female","Male","Lower-income group","Higher-income group","Fish for food","Non-fishing"]
    fig,axes=plt.subplots(1,3,figsize=(13,5.5)); yy=np.arange(len(gorder))
    for col,a in enumerate(attrs_show):
        ax=axes[col]; ww=[subgroup_fits[g]["wtp"][a]["wtp"] for g in gorder]; elo=[subgroup_fits[g]["wtp"][a]["wtp"]-subgroup_fits[g]["wtp"][a]["ci_lo"] for g in gorder]; ehi=[subgroup_fits[g]["wtp"][a]["ci_hi"]-subgroup_fits[g]["wtp"][a]["wtp"] for g in gorder]
        ax.errorbar(ww,yy,xerr=[elo,ehi],fmt="o",color=cols[a],ecolor="#7f8c8d",elinewidth=1.3,capsize=3,markersize=8); ax.axvline(0,color="black",lw=.6); ax.set_yticks(yy); ax.set_yticklabels(glabel if col==0 else [],fontsize=10); ax.set_title(titles[a],fontweight="bold"); ax.invert_yaxis(); ax.set_xlabel("Stated WTP ($/lb)"); ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Stated Willingness-to-Pay by Consumer Subgroup (Conditional Logit, N=359)",fontweight="bold",y=1.02); fig.tight_layout();
    for ext in ["png","tiff","eps"]: fig.savefig(out/f"Figure_2.{ext}",dpi=600,bbox_inches="tight")
    plt.close(fig)

    D={(r["dimension"],r["attribute"]):r for r in diffs}; dorder=["Age","Gender","Income","Fishing"]; dlabels={"Age":"Age\n(Young − Adult)","Gender":"Gender\n(Female − Male)","Income":"Income group\n(Lower − Higher)","Fishing":"Fishing engagement\n(Fish for food − Non-fishing)"}
    fig,axes=plt.subplots(1,3,figsize=(13,3.6)); yy=np.arange(4)
    for col,a in enumerate(attrs_show):
        ax=axes[col]
        for i,dim in enumerate(dorder):
            rr=D[(dim,a)]; d=rr["diff"]; se=rr["se_diff"]; sig=rr["p"]<.05
            style={"fmt":"o","markersize":10,"markerfacecolor":cols[a],"markeredgecolor":"black","markeredgewidth":1.3} if sig else {"fmt":"o","markersize":8,"markerfacecolor":"white","markeredgecolor":cols[a],"markeredgewidth":1.6}
            ax.errorbar([d],[i],xerr=[[1.96*se],[1.96*se]],ecolor=cols[a],elinewidth=1.3,capsize=3,**style)
        ax.axvline(0,color="black",lw=.8); ax.set_yticks(yy); ax.set_yticklabels([dlabels[d] for d in dorder] if col==0 else [],fontsize=9.5); ax.invert_yaxis(); ax.set_title(titles[a],fontweight="bold"); ax.set_xlabel("Difference in stated WTP ($/lb)"); ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Between-Group Differences in Stated WTP, with 95% CIs\n(filled marker = p<0.05, uncorrected; none survive Bonferroni correction for 12 comparisons)",fontweight="bold",y=1.08); fig.tight_layout();
    for ext in ["png","tiff","eps"]: fig.savefig(out/f"Figure_3.{ext}",dpi=600,bbox_inches="tight")
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--responses", required=True, help="Final Qualtrics XLSX export (not the 74-person pilot CSV)")
    ap.add_argument("--qsf", required=True, help="Final/main-wave QSF; expected SurveyID SV_czN3YznDlKbv1l3")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--main-campaign", default=MAIN_CAMPAIGN)
    ap.add_argument("--lcm-starts-3", type=int, default=35)
    ap.add_argument("--lcm-starts-4", type=int, default=80)
    ap.add_argument("--seed", type=int, default=20260907)
    args=ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)

    print("[1/10] Parsing QSF and raw survey...", flush=True)
    _,cards=parse_final_qsf(args.qsf)
    data=load_qualtrics_xlsx(args.responses)
    long_all,audit=reconstruct_choices(data,cards)
    print("[2/10] Reconstructing analytical sample...", flush=True)
    main,long_df,sample_counts=make_analytical_sample(data,long_all,args.main_campaign)
    # Audit count restricted to final N=359 sample
    final_ids=set(main.resp_id)
    audit["n_price_only_misclassified_tasks_final_sample"] = sum(x["resp_id"] in final_ids for x in audit["price_only_misclassified_tasks"])
    with open(out/"choice_reconstruction_audit.json","w") as f: json.dump(jsonable(audit),f,indent=2)
    with open(out/"sample_flow.json","w") as f: json.dump(sample_counts,f,indent=2)
    long_df.to_csv(out/"choice_long_analytical_sample.csv",index=False)
    demo=scrub_pii(main); demo.to_csv(out/"analytical_sample_demographics.csv",index=False)

    print("[3/10] Conditional logit and subgroup models...", flush=True)
    grouped=make_group_variables(long_df,demo)
    cl=fit_cl(grouped)
    subgroup_fits,diffs,gender_extra=subgroup_analysis(grouped,cl)
    sens=optout_sensitivity(long_df,grouped,cl)
    pairwise=[wtp_difference_test(cl,*pair) for pair in [("local","sust"),("local","fresh"),("sust","fresh")]]

    print("[4/10] Population-weighting sensitivity...", flush=True)
    weighting_rows,weighting_diag=population_weighting_sensitivity(long_df,demo,cl)

    print("[5/10] Panel mixed logit (200 draws)...", flush=True)
    mxl200=fit_mxl(long_df,200)
    print("[6/10] Mixed-logit 1,000-draw robustness...", flush=True)
    mxl1000=fit_mxl(long_df,1000,start=mxl200["theta"],compute_se=False)
    mxl200["robustness_1000"]={"ll":mxl1000["ll"],"sq_mean":mxl1000["sq_mean"],"sq_sd":mxl1000["sq_sd"],"wtp":mxl1000["wtp"]}
    print("[7/10] Latent-class model multistart search...", flush=True)
    lcm=fit_lcm_candidates(long_df,cl,args.lcm_starts_3,args.lcm_starts_4,args.seed)
    print("[8/10] Appendix interaction robustness...", flush=True)
    interactions=interaction_robustness(long_df)
    fish_rows,fish_n=local_fishery_table(demo)

    print("[9/10] Writing tables and figures...", flush=True)
    write_main_tables(out,cl,mxl200,lcm,subgroup_fits)
    pd.DataFrame([{"Attribute":a, "Stated WTP":cl["wtp"][a]["wtp"], "SE(WTP)":cl["wtp"][a]["se"], "CI lower":cl["wtp"][a]["ci_lo"], "CI upper":cl["wtp"][a]["ci_hi"], "p(coef)":cl["p"][ATTRS.index(a)]} for a in WTP_ATTRS]).to_csv(out/"Appendix_A1_WTP_CI.csv",index=False)
    pd.DataFrame(pairwise).to_csv(out/"Appendix_A1_pairwise_WTP_tests.csv",index=False)
    mxl_robust_rows=[]
    for a in WTP_ATTRS:
        v200=float(mxl200["wtp"][a]); v1000=float(mxl1000["wtp"][a])
        mxl_robust_rows.append({"attribute":a,"wtp_200_draws":v200,"wtp_1000_draws":v1000,"absolute_change":abs(v1000-v200)})
    pd.DataFrame(mxl_robust_rows).to_csv(out/"Appendix_A2_MXL_draw_robustness.csv",index=False)
    pd.DataFrame([{"Classes":C,**stats} for C,stats in sorted(lcm["fit_stats"].items())]).to_csv(out/"Appendix_A3_LCM_fit.csv",index=False)
    pd.DataFrame(sens).to_csv(out/"Appendix_A4_optout_sensitivity.csv",index=False)
    pd.DataFrame(fish_rows).to_csv(out/"descriptive_local_fisheries.csv",index=False)
    pd.DataFrame(interactions["terms"]).to_csv(out/"Appendix_A5_interactions.csv",index=False)
    with open(out/"Appendix_A5_interactions_summary.json","w") as f: json.dump(jsonable({k:v for k,v in interactions.items() if k not in ("pairwise_fit","full_factorial_fit")}),f,indent=2)
    pd.DataFrame(weighting_rows).to_csv(out/"Appendix_A6_weighting_sensitivity.csv",index=False)
    with open(out/"Appendix_A6_weighting_diagnostics.json","w") as f: json.dump(jsonable(weighting_diag),f,indent=2)
    pd.DataFrame(diffs).to_csv(out/"subgroup_core_12_tests.csv",index=False)
    pd.DataFrame(gender_extra).to_csv(out/"subgroup_gender_species_tests.csv",index=False)

    make_figures(out,cl,subgroup_fits,diffs)

    results={
        "sample_flow":sample_counts,
        "choice_audit":{"equal_price_cards":audit["equal_price_cards"],"price_only_misclassified_tasks_final_sample":audit["n_price_only_misclassified_tasks_final_sample"]},
        "CL":cl,"pairwise_WTP_tests":pairwise,"MXL_200":mxl200,"LCM":lcm,
        "subgroup_differences":diffs,"interaction_robustness":{k:v for k,v in interactions.items() if k not in ("pairwise_fit","full_factorial_fit")},
        "population_weighting_sensitivity":{"rows":weighting_rows,"diagnostics":weighting_diag},
        "local_fisheries_denominator":fish_n,
    }
    with open(out/"all_results.json","w") as f: json.dump(jsonable(results),f,indent=2)
    print("[10/10] Complete.", flush=True)

    print("Analysis complete.")
    print(f"Final analytical N = {sample_counts['final_n']}")
    print("CL WTP:", {a:round(cl['wtp'][a]['wtp'],2) for a in WTP_ATTRS})
    print("MXL WTP:", {a:round(mxl200['wtp'][a],2) for a in WTP_ATTRS})
    print("LCM BIC:", {C:round(x['BIC'],1) for C,x in lcm['fit_stats'].items()})
    print("LCM shares:", [(c['label'],round(100*c['share'],1)) for c in lcm['classes']])
    print(f"Pairwise-interaction Wald chi2(3)={interactions['wald_chi2_3']:.2f}, p={interactions['wald_p']:.3f}")
    print(f"Full-factorial interaction Wald chi2(4)={interactions['wald_chi2_4']:.2f}, p={interactions['wald4_p']:.3f}")
    print(f"All-three WTP (pairwise model)=${interactions['all_three_wtp']:.2f}/lb, 95% CI {interactions['all_three_ci'][0]:.2f} to {interactions['all_three_ci'][1]:.2f}")
    print(f"All-three WTP (full factorial)=${interactions['all_three_wtp_full_factorial']:.2f}/lb, 95% CI {interactions['all_three_ci_full_factorial'][0]:.2f} to {interactions['all_three_ci_full_factorial'][1]:.2f}")
    wf={r["attribute"]:r["weighted_n356_wtp"] for r in weighting_rows}
    print("Population-weighted CL WTP:", {a:round(wf[a],2) for a in ["local","sust","fresh"]})
    print(f"Weighting effective sample size = {weighting_diag['effective_sample_size']:.1f}")
    print(f"Outputs written to: {out.resolve()}")

if __name__=="__main__": main()
