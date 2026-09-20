# Contributing and data-safety check

Before opening a pull request, ensure `git status` contains no raw survey exports, pseudonymized/individual choice records, demographics, per-respondent model diagnostics, participant-level reconstruction logs, identifiable or re-identifiable information, tokens, or institutional documents. Do not override `.gitignore` with `git add -f` to publish respondent-level data.

Use a separate controlled storage location for source files and complete generated `outputs/`. Do not commit an unreviewed ZIP of the full reproducibility or open-data candidate package. Proposed changes to licensing or data-release scope must be approved by project authors and institution first.
