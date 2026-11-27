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
  git clone https://github.com/OWNER/REPO.git
  cd REPO
  git config user.name "Your Name"; git config user.email "you@example.com"
  ```
  To push you need a **Personal Access Token** instead of your password:
  GitHub → Settings → Developer settings → Fine-grained tokens → access to this repo only, *Contents: Read and write*.

## Daily commands
```bash
git pull                      # get everyone's changes
git add notebooks/02_ab_eda.ipynb docs/figures/fig1.png
git commit -m "EDA: arousal by parliament over time"
git push
```
If `git push` is rejected: `git pull`, then `git push` again.
If you get a conflict in a file that isn't yours, call the ML lead and don't panic.

## Turn on the website (one time, repo owner)
Settings → Pages → Source: *Deploy from a branch* → Branch `main`, folder `/docs` → Save.
After about a minute the site is live at `https://OWNER.github.io/REPO/`.
(On a free plan, Pages needs a **public** repo. You can make it public close to the deadline.)

## Leaderboard etiquette
Only **10 submissions** for the whole team. Submit only when CV improved, and log each one:

| # | time | model / change | CV RMSE | LB score |
|---|------|----------------|---------|----------|
| 1 |      | ridge baseline |         |          |
