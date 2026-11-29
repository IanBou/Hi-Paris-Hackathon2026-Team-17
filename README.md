# Hi!ckathon #7 — AI & Democracy · Team 17

**Label-free measurement of valence and arousal in four parliaments.** We score 372,812 speeches from
the UK House of Commons, the US Congress and the French Assemblée nationale and Sénat for
**valence** (negative → positive) and **arousal** (calm → agitated), without training labels and
without any pretrained model.

**Leaderboard (Lin's CCC): 0.51 valence / 0.59 arousal**, against 0.40 / 0.18 for the emotion lexicon alone.

- **Website:** https://ianbou.github.io/Hi-Paris-Hackathon2026-Team-17/ (source: [`docs/index.html`](docs/index.html))
- **Scientific paper:** [`report/Team17_Paper.pdf`](report/Team17_Paper.pdf)
- **White Book:** [`report/Team17_WhiteBook.pdf`](report/Team17_WhiteBook.pdf)

> Built during the **Hi!ckathon #7** organised by Hi! PARIS (IP Paris × HEC Paris).

## Team

Ian Bourgin, Nael El Dajani, Étienne Launay de Jesus, Rayan Khlifi, Arsène Nadaud

## Run the model

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put the competition files in `data/` (see [`data/README.md`](data/README.md)), then from the repo root:

```bash
# inference with the saved model (checkpoints/model.joblib), no training, a few seconds
python src/run_pipeline.py --nrows 10000                       # first 10,000 lines of the test file
python src/run_pipeline.py --test-file path/to/file.csv --nrows 10000   # any file with the same columns
python src/run_pipeline.py                                     # full test set

# retrain the model on the training speeches and save the checkpoint (~1 minute)
python src/run_pipeline.py --retrain --save-checkpoint
```

Output: `outputs/final/submission_final.csv` (full test set) or `outputs/final/submission_sample.csv`,
with columns `id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean`. The checkpoint holds the
two ridge models of component D (with their preprocessing), the stacking weights and the target's
mean and sd; retraining also prints the expected score and the score lost when each component is removed.

## How it works

Five interpretable components are computed for every speech, each standardised:

| | Component | Module |
|---|---|---|
| **B** | context: shrunk mean lexicon score of the speech's parliament × year | `src/components.py` |
| **R** | own words: the speech's lexicon score minus B | `src/components.py` |
| **S** | style: signed mean of rank-Gauss rhetorical-cue densities (exclamations, intensifiers, hedges, thanks…) | `src/components.py` |
| **D** | distilled style: ridge regression trained from scratch on the training speeches to predict S from 154 non-lexicon features | `src/distill.py` |
| **N** | negation: change in the lexicon score if negated words were flipped, f·(1 − 2m) | `src/lexicon_plus.py` |

They are combined with least-squares weights computed from correlations only,
**w = (C + λI)⁻¹ ρ** (`src/stack.py`), where C is the correlation matrix of the components and ρ the
measured correlation of each component with the target. The weighted sum is standardised, put on the
target's scale (ŷ = μ + σ·z) and clipped to [0, 1]. `src/run_pipeline.py` chains all steps.

The model uses only 14 numbers from the leaderboard, written in `src/run_pipeline.py`: the target's
mean and standard deviation (from 3 probe submissions) and the score of each component uploaded
alone, for each target. No label of any speech is used. Details and limits are in the paper.

## Repository

```
src/
  run_pipeline.py   end-to-end model (entry point)
  components.py     components B, R, S and shared helpers
  distill.py        component D (ridge distillation of S)
  lexicon_plus.py   component N (negation)
  stack.py          least-squares weights and ablation
checkpoints/        saved model (model.joblib)
report/             scientific paper and White Book (PDF)
docs/               website (GitHub Pages: Settings > Pages > main, /docs)
data/               competition files, not committed (see data/README.md)
requirements.txt
```

`components.py`, `distill.py`, `lexicon_plus.py` and `stack.py` can also be run on their own
(see their docstrings); `run_pipeline.py` is the only command needed to reproduce the predictions.
