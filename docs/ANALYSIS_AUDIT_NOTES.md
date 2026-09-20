# Analysis audit notes

The reproducibility code reflects the independent audit performed during manuscript revision.

The key correction was to reconstruct each selected DCE alternative from the complete selected profile rather than price alone. Four choice cards contain equal prices for the two offered products; a price-only matching rule therefore assigned the wrong product on 33 of 2,154 tasks in the final N=359 analytical sample.

The final script:
1. parses the final QSF and checks its SurveyID;
2. isolates the final/main-wave campaign;
3. reconstructs choices from price + species/grade + Hawaiʻi origin + freshness + sustainability;
4. applies the 40-minute and persistent-opt-out exclusions;
5. estimates the CL, MXL, LCM, subgroup, sensitivity, and interaction analyses reported in the revised manuscript;
6. writes tables, figures, and machine-readable audit files.

The 74-person first pilot is a separate survey version and must not be pooled with the final manuscript analysis.


Latent-class model selection note: the three-class solution has a modestly lower BIC than the two-class solution, but it mainly splits the smaller two-class segment while leaving the larger class essentially unchanged. The manuscript therefore retains the two-class LCM for parsimony and interpretability and treats the three- and four-class fits as sensitivity analyses.
