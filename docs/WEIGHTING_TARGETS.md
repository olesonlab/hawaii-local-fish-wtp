# Appendix A.6 population-weighting targets

The post-stratification sensitivity analysis rakes respondent weights by iterative proportional fitting to **2019 Hawaiʻi adult population margins** for binary sex, age, and county. The manuscript cites the U.S. Census Bureau (2020) for these population estimates.

The exact target counts hard-coded in `analysis_lib.py` are:

| Margin | Category | Count |
|---|---|---:|
| Sex | Male | 554,053 |
| Sex | Female | 561,951 |
| Age | ≤34 | 318,869 |
| Age | >34 | 797,135 |
| County | Hawaiʻi | 158,312 |
| County | Honolulu | 769,692 |
| County | Kauaʻi | 56,631 |
| County | Maui | 131,369 |

Each margin sums to 1,116,004 adults. Maui and Molokaʻi survey respondents are mapped to the Maui County target. The three analytical-sample respondents whose survey sex response was `Other` or `Prefer not to answer` are excluded from this sensitivity analysis only, leaving weighted N=356.

Weights are not trimmed because the observed range is modest (approximately 0.35–2.54). Weighted CL uncertainty uses a respondent-clustered sandwich covariance with the post-stratification weights treated as fixed. The weighted analysis is a **sensitivity analysis**, not a claim that the online-panel sample becomes a probability sample after weighting.
