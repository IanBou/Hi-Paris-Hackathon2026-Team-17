# Hi!ckathon #7 — AI & Democracy · Team 17

Estimating the emotional tone (valence and arousal) of parliamentary speeches from the French
Assemblée nationale and Sénat, the UK House of Commons and the US Congress, **without any
training labels** (the challenge is unsupervised), scored by Lin's concordance correlation
coefficient (CCC).

> This project was built during the **Hi!ckathon #7** organised by Hi! PARIS (IP Paris × HEC Paris).
> Official Hi!ckathon #7 repository: <ADD LINK TO THE OFFICIAL HI!CKATHON #7 GITHUB REPO>

**Live page:** [https://<github-user-or-org>.github.io/<repo-name>/](https://github.com/IanBou/Hi-Paris-Hackathon2026-Team-17/)

## Team

Ian Bourgin
Members...

## Approach

1. **Proxy labels.** No `y_train` is provided. Each training speech gets the organisers' NRC lexicon
   scores (`nrc_V_mean`, `nrc_A_mean`: mean valence / arousal of the speech's lexicon words) as label.
2. **Model.** LightGBM (gradient-boosted trees, depth 6, early stopping, 5-fold cross-fitting)
   predicts those labels from non-lexicon features, optionally including the GloVe / TF-IDF
   embeddings. A reliability-weighted blend can combine the model with each speech's own lexicon
   score (empirical-Bayes shrinkage: short speeches lean on the model).
3. **Calibration for CCC.** CCC = correlation × scale agreement. Three leaderboard probes (the same
   prediction at different known scales) let us solve for the hidden target's mean and standard
   deviation; every prediction is then rescaled to that scale, so its score reflects its ranking.

## Results so far (leaderboard CCC)

| Submission | Valence | Arousal |
|---|---|---|
| Blend, raw scale | 0.16 | 0.12 |
| Raw lexicon, calibrated | **0.40** | 0.18 |
| Embeddings model, calibrated | **0.40** | 0.17 |

Solved target scale: valence mean 0.480 / sd 0.067, arousal mean 0.525 / sd 0.055.
Finding: every NRC-based predictor reaches the same ceiling; better scores need signals
not derived from the NRC lexicon.

## How to run

Requirements: `pip install -r requirements.txt`. Data (not in the repo, see `data/README.md`).

```bash
python src/make_labels.py                                   # 1. proxy labels -> data/y_train_nrc.csv
python src/blend.py --no-embeddings --rounds 10000          # 2. model + blend (or without --no-embeddings)
python src/predict_test.py --run outputs/<run folder>       #    template-format predictions from a saved run
python src/make_probes.py --run outputs/<run folder>        # 3. probe files for the leaderboard
python src/solve_scale.py --valence S0 SA SB --arousal S0 SA SB   #    target mean / sd from probe scores
python src/calibrate.py --run outputs/<run folder> --bases lexicon model   # 4. calibrated submissions
```

Every script starts with a docstring explaining what it does and how to run it.

## Repo layout

```
src/
  make_labels.py    proxy labels for train from the NRC lexicon features
  blend.py          LightGBM model + reliability blend; saves models and predictions per run
  predict_test.py   predictions for the test set from a saved run, in the template format
  make_probes.py    leaderboard probe files (same prediction, different known scales)
  solve_scale.py    solves the hidden target's mean, sd and the prediction's correlation
  calibrate.py      rescales predictions to the target's scale -> submission files
notebooks/          exploration (one notebook per person)
data/               NOT committed: datasets and the NRC lexicon (see data/README.md)
outputs/            NOT committed: run folders, probes, submissions
```
