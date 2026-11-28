# Team guide: Git without pain

## The 3 rules
1. **Pull before you start** working, **push when you stop** (at least every hour).
2. **Only edit your own files.** Notebooks are personal: `notebooks/NN_initials_topic.ipynb`.
   Shared code goes in `src/` and only the ML lead edits it.
3. **Never commit data or models.** `.gitignore` handles it, but don't force-add anything with `-f`.

## No-install options
- **Browser editing:** on the repo page, press `.` to open VS Code in your browser. Edit, then use *Source Control → Commit & Push*.
- **Upload files** (figures, PDFs): repo page → *Add file → Upload files*.
- **HFactory** (where the data and GPUs are): open a terminal in JupyterLab/VS Code and run
  ```bash
  git clone https://github.com/IanBou/Hi-Paris-Hackathon2026-Team-17.git
  cd Hi-Paris-Hackathon2026-Team-17
  git config user.name "Your Name"; git config user.email "you@example.com"
  ```
  To push you need a **Personal Access Token** instead of your password:
  GitHub → Settings → Developer settings → Fine-grained tokens → access to this repo only, *Contents: Read and write*.

## Daily commands
```bash
git pull                      # get everyone's changes
git add notebooks/02_ab_eda.ipynb
git commit -m "EDA: arousal by parliament over time"
git push
```
If `git push` is rejected: `git pull`, then `git push` again.
If you get a conflict in a file that isn't yours, call the ML lead and don't panic.

## Turn on the website (one time, repo owner)
Settings → Pages → Source: *Deploy from a branch* → Branch `main`, folder `/docs` → Save.
After about a minute the site is live at `https://ianbou.github.io/Hi-Paris-Hackathon2026-Team-17/`.

## Leaderboard
Metric: **Lin's concordance correlation coefficient (CCC)**, one leaderboard for valence and one for
arousal. **20 submissions** for the whole team. Files must match `data/y_test_zero.csv` exactly,
values in [0, 1], **Unix line endings** (the scripts in `src/` already write them correctly).
Log every submission:

| # | file | what it is | valence | arousal |
|---|------|------------|---------|---------|
| 1 | submission_blend_no_embeddings_20261128_unix.csv | blend, raw scale (probe 0) | 0.16 | 0.12 |
| 2 | probes/probe_A.csv | probe: blend, 3x spread | 0.19 | 0.14 |
| 3 | probes/probe_B.csv | probe: blend, 3x spread, mean +0.05 | 0.14 | 0.17 |
| 4 | probes/calibrated_lexicon.csv | raw lexicon, calibrated | 0.40 | 0.18 |
| 5 | probes/calibrated_model.csv | embeddings model, calibrated | 0.40 | 0.17 |
