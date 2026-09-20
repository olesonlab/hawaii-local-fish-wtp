# Code map

## Entry point
- `code/run_analysis.py` — runs the complete manuscript analysis and writes all tables, appendices, audit files, model outputs, and Figures 1–3.

## Core analytical library
- `code/analysis_lib.py`
  - `parse_final_qsf` — parses and validates the final Qualtrics QSF design.
  - `reconstruct_choices` — exact choice reconstruction from price + species/grade + Hawaiʻi origin + freshness + sustainability; audits the former price-only mismatch.
  - `make_analytical_sample` — final-wave restriction, duration exclusion, and persistent-opt-out exclusion.
  - `fit_cl`, `wtp_delta`, `wtp_difference_test` — conditional logit, Hessian covariance, delta-method WTP/CIs and pairwise WTP tests.
  - `fit_mxl` — panel mixed logit with normal random status-quo coefficient, Halton draws, numerical Hessian uncertainty; run at 200 draws plus 1,000-draw robustness.
  - `fit_lcm_candidates` — 2-, 3-, and 4-class latent-class models with deterministic multistart searches, AIC/BIC, retained 2-class solution, posterior probabilities and entropy diagnostics, and 3-class sensitivity shares.
  - `subgroup_analysis` — gender, age, income, and fishing-engagement subgroup CL models and between-group WTP tests.
  - `optout_sensitivity` — alternative persistent-opt-out exclusion thresholds.
  - `population_weighting_sensitivity`, `fit_cl_weighted` — Appendix A.6 raking to 2019 Hawaiʻi adult sex/age/county margins and respondent-clustered weighted CL uncertainty.
  - `local_fishery_table` — respondent recognition of Hawaiʻi fishery types as local (descriptive output; no longer a standalone appendix subsection).
  - `interaction_robustness` — pairwise and three-way local × sustainability × freshness interactions with respondent-clustered covariance, a 3-df omnibus test of the pairwise terms, and a 4-df joint test including the three-way term.

## Manuscript mapping
- Table 2 → `Table_2_conditional_logit.csv`
- Table 3 → `Table_3_panel_mixed_logit.csv`
- Table 4 → `Table_4_gender_WTP.csv`
- Table 5 → `Table_5_latent_classes.csv` (retained 2-class solution)
- Appendix A.1 → `Appendix_A1_WTP_CI.csv`, `Appendix_A1_pairwise_WTP_tests.csv`
- Appendix A.2 → `Appendix_A2_MXL_draw_robustness.csv`
- Appendix A.3 → `Appendix_A3_LCM_fit.csv`; full LCM diagnostics also in `all_results.json`
- Appendix A.4 → `Appendix_A4_optout_sensitivity.csv`
- Appendix A.5 → `Appendix_A5_interactions.csv`, `Appendix_A5_interactions_summary.json`
- Appendix A.6 → `Appendix_A6_weighting_sensitivity.csv`, `Appendix_A6_weighting_diagnostics.json`
- Descriptive local-fishery recognition counts → `descriptive_local_fisheries.csv`
- Figures 1–3 → generated in PNG/TIFF/EPS by `run_analysis.py`

## Important modeling choice
The package estimates 2-, 3-, and 4-class LCMs. BIC is modestly lowest for three classes, but the manuscript retains two classes for parsimony and interpretability because the third class mainly subdivides the smaller two-class segment while leaving the large class essentially unchanged. The 3- and 4-class fits remain fully reproducible as sensitivity analyses.

## Experimental-design provenance

See `docs/DCE_DESIGN_NOTE.md`. The final 60-task design was generated in Ngene by the study statistician; this archive reconstructs the realized Qualtrics design and all downstream analyses, but does not regenerate the original Ngene optimization because the Ngene project file is not available here.

## Fast weighting-only entry point
- `code/run_weighting_sensitivity.py` — reruns Appendix A.6 from `analytical_sample_demographics.csv` and `choice_long_analytical_sample.csv` without rerunning MXL/LCM.
