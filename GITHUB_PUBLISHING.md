# GitHub publishing checklist

This repository has been prepared locally. Publishing is a separate action requiring access to an authorized GitHub account.

1. Confirm the destination GitHub account or organization and desired repository visibility. Begin as **private** until project-author code licensing and repository scope are approved; the committed content contains no respondent-level files.
2. Connect the GitHub integration in ChatGPT or authenticate with GitHub CLI on your own computer.
3. With GitHub CLI, from the extracted repository directory:

   ```bash
   gh repo create hawaii-local-fish-wtp --private --source=. --remote=origin --push
   ```

4. Review GitHub's **Files** view and Actions run. Do not add the raw Qualtrics workbook, final QSF, respondent-level public-data candidate, restricted audit CSV/JSON, IRB/consent records, or generated `outputs/` directory.
5. Confirm an appropriate code license with authors/institution before making the code freely reusable. Confirm ethical permissions before any separate public respondent-data deposit.

The initial local commit was created by an automated packaging process with a non-personal placeholder author; you may amend its metadata on your own computer before publishing if desired.
