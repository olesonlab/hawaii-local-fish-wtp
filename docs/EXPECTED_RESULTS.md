# Expected checkpoints

These are rounded checkpoints for confirming that the final/main-wave data and QSF have been supplied correctly.

## Reconstruction
- main-wave completed responses: 412
- duration > 40 min: 17
- additional 6/6 persistent opt-outs: 36
- final analytical N: 359
- choice tasks: 2,154
- equal-price cards: Q8.5.2, Q8.5.6, Q8.9.4, Q8.10.4
- tasks that the former price-only reconstruction miscoded in the final sample: 33

## Conditional-logit stated WTP ($/lb)
- Ahi highest: 12.585
- Ahi medium: 6.306
- Ahi cooking: 3.707
- Ono: -2.366
- Hawaiʻi origin: 10.151
- fresh/never frozen: 6.018
- sustainability certification: 10.816
- log likelihood: approximately -2066.370


## Latent-class model
- retained primary specification: 2 classes
- class shares: approximately 56.3% and 43.7%
- 2-class BIC: approximately 3895.9
- 3-class BIC: approximately 3891.0 (modest improvement; sensitivity specification)
- 4-class BIC: approximately 3900.3
- normalized entropy (2-class): approximately 0.762
- mean maximum posterior class probability (2-class): approximately 0.935

## Interaction robustness
- pairwise-interaction joint cluster-robust Wald chi-square(3): approximately 6.217, p approximately 0.1015
- full-factorial joint cluster-robust Wald chi-square(4): approximately 6.225, p approximately 0.1830
- local × sustainability: beta approximately 0.034, p approximately 0.817
- local × freshness: beta approximately 0.393, p approximately 0.013
- sustainability × freshness: beta approximately 0.077, p approximately 0.602
- three-way interaction: beta approximately -0.039, p approximately 0.891
- all-three bundle WTP (pairwise-interaction model): approximately $26.61/lb, 95% CI approximately $18.81–$34.41
- all-three bundle WTP (full factorial): approximately $26.53/lb, 95% CI approximately $18.70–$34.36
- all-three bundle WTP: approximately $26.607/lb; 95% CI approximately $18.807–$34.407


## Post-stratification weighting sensitivity (Appendix A.6)
- weighting-eligible N: 356
- respondent weight range: approximately 0.351 to 2.543
- effective sample size: approximately 249.8
- weighted Hawaiʻi-origin WTP: approximately $10.06/lb
- weighted sustainability WTP: approximately $8.25/lb
- weighted fresh/never-frozen WTP: approximately $5.51/lb
- unweighted N=356 subset estimates should be nearly identical to the N=359 full-sample estimates

The MXL and LCM are simulation/non-convex models and take materially longer to run. See README.md for the fixed draw/seed settings used in the manuscript.
