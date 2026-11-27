# Hi!ckathon #7 — AI & Democracy · Team <TEAM NAME>

Predicting the emotionality (Valence / Arousal) of parliamentary speeches (FR Senate & Assemblée nationale, US Congress, UK Commons, IT, DE), and using it to answer a societal question.

> This project was built during the **Hi!ckathon #7** organised by Hi! PARIS (IP Paris × HEC Paris).
> Official Hi!ckathon #7 repository: <ADD LINK TO THE OFFICIAL HI!CKATHON #7 GITHUB REPO>

**Live page:** https://<github-user-or-org>.github.io/<repo-name>/

## Team

| Name | Role | Owns |
|------|------|------|
| <you> | ML lead | `src/`, leaderboard submissions |
| <teammate 2> | Data & insights | `notebooks/02_eda_*.ipynb`, figures |
| <teammate 3> | Web page | `docs/` |
| <teammate 4> | Paper, White Book & pitch | `paper/`, pitch |

## Quick start (this is also what we run at the code assessment)

```bash
pip install -r requirements.txt
# 1. put the HFactory files in data/  (train.csv, test.csv): see data/README.md
# 2. set column names in src/config.py (from the variable dictionary)
python -m src.train   --nrows 10000          # preprocessing + training on 10k rows
python -m src.predict --nrows 10000          # preprocessing + inference -> outputs/submissions/
```

Full run: drop `--nrows`.

## Repo layout

```
src/            pipeline: config, data loading, features, model, train, predict
notebooks/      exploration (one notebook per person, prefix with your initials)
docs/           GitHub Pages site (Settings → Pages → branch main, folder /docs)
paper/          2-page scientific paper + 1-page White Book (outlines inside)
data/           NOT committed: datasets from HFactory
outputs/        NOT committed: models, predictions
```

## Deliverables checklist (deadline Sunday 4 PM, HFactory submission form)

- [ ] Code (.py / .ipynb), runnable live on 10,000 rows
- [ ] Predictions CSV on the leaderboard (max **10** submissions in total, so use them wisely)
- [ ] Scientific paper, **2 pages max** (sections I, III, IV), PDF
- [ ] White Book, **1 page max** (section II), PDF
- [ ] Web page link (github.io)
- [ ] Short video
- [ ] Attend the code assessment, Sunday 4–5 PM
- [ ] (if finalist) 3-minute pitch on Monday
