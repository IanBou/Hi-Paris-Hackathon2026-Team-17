# Hi!ckathon #7 — AI & Democracy · Team 17

Predicting the emotionality (Valence / Arousal) of parliamentary speeches (FR Senate & Assemblée nationale, US Congress, UK Commons, IT, DE), and using it to answer a societal question.

> This project was built during the **Hi!ckathon #7** organised by Hi! PARIS (IP Paris × HEC Paris).
> Official Hi!ckathon #7 repository: <ADD LINK TO THE OFFICIAL HI!CKATHON #7 GITHUB REPO>

**Live page:** [https://<github-user-or-org>.github.io/<repo-name>/](https://github.com/IanBou/Hi-Paris-Hackathon2026-Team-17/)

## Team

Ian Bourgin
Members...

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

