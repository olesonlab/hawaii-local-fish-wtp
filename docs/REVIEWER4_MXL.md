# Reviewer 4: repeated-choice mixed logit

The R2 supplementary Section S9 reports the expanded MXL. Use the corrected full-profile choice reconstruction from the existing pipeline. The input CSV is confidential and must stay in local `outputs/`, never in the repository.

```bash
python code/reviewer4_mixed_logit.py --self-test
python code/reviewer4_mixed_logit.py --choices outputs/choice_long_analytical_sample.csv --out outputs/reviewer4_baseline --baseline-only
python code/reviewer4_mixed_logit.py --choices outputs/choice_long_analytical_sample.csv --out outputs/reviewer4_mxl
```

Use fresh output directories. Reference outputs are aggregate only; Table S9 uses model_comparison.csv, S10 coefficients.csv, S11 wtp_distributions.csv, S12 draw_stability.csv. Optimization diagnostics and run settings are included. Price is constrained negative and fixed across respondents; four random coefficients are independent normal, held constant across six tasks.
