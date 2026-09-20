# Discrete-choice design provenance

The final discrete-choice experiment was designed by the study statistician in **Ngene (ChoiceMetrics)** using a D-efficient design with uninformative (zero) priors. The final survey contained 60 choice tasks arranged in 10 blocks of six tasks.

This reproducibility archive contains the code needed to reconstruct the **realized final design and respondent choices from the final Qualtrics QSF/XLSX files** and to reproduce all analyses, tables, and figures. It does **not** recreate the original Ngene optimization itself because the original Ngene project/design script is not part of the available project archive.

Accordingly, the reproducible chain is:

1. final Ngene-designed choice tasks as implemented in Qualtrics;
2. exact card recovery from the final QSF;
3. full-profile matching of respondent choices;
4. model estimation and figure/table generation in Python.

If the original Ngene project file becomes available, it can be deposited as an additional design-source file without changing any of the analysis code or results in this archive.
