"""Step 2: model + shrinkage blend for valence and arousal on the test set.

HOW TO RUN (from the repo root, with the .venv active; needs data/y_train_nrc.csv from step 1):
    python src/blend.py                      # full data
    python src/blend.py --sample 0.05        # quick trial on a random 5% of rows (all parliaments)
    python src/blend.py --folds 3 --lr 0.1   # faster, slightly less accurate
    python src/blend.py --no-embeddings      # model without GloVe / TF-IDF (see EMBEDDING_PREFIXES)

Idea
----
nrc_V_mean / nrc_A_mean are noisy measurements of a speech's tone: a mean over n matched words has
noise variance sigma^2 / n, so short speeches are unreliable. We combine two estimates per speech:
  - its own lexicon score (precise when n is large),
  - a model's prediction from NON-lexicon features (style, vocabulary, parliament, year), which does
    not share the lexicon's word-sampling noise,
weighting each by its reliability (empirical Bayes / Fay-Herriot shrinkage):
    final = y_hat + w * (lexicon - y_hat),   w = tau_r^2 / (tau_r^2 + sigma^2 / n)
where tau_r^2 is how much true tone varies around the model's prediction. n large -> w ~ 1 (trust
the lexicon); n small -> w ~ 0 (trust the model); n = 0 -> the model's prediction.

Steps
-----
1. Load train features + step-1 labels (merged on id); training uses speeches with >= 1 lexicon match.
2. Inputs: every feature except the NRC-derived families nrc_* (B) and ctx_* (H). If the model saw
   them, its prediction would carry the same noise and the blend would do nothing.
3. LightGBM, reliability-weighted, with K-fold cross-fitting: every train speech gets an
   out-of-fold (OOF) prediction from a model that never saw it. Inside each fold, 10% of the training
   part is held back for early stopping. A final model is then refit on all train data.
4. sigma^2 and tau_r^2 are estimated on train from the OOF residuals (method of moments).
5. The blend is applied to the test set.
6. Checks are printed. No submission file is written. Everything from the run is saved in one
   folder, e.g. outputs/blend_no_embeddings_full_20261128_1120/:
       model_valence.txt, model_arousal.txt   final LightGBM models (text format; reload with
                                              lightgbm.Booster(model_file=...))
       run_info.json                          settings, inputs, noise estimates, OOF scores
       test_predictions.csv                   id + lexicon / model / weight / blend per target
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = ROOT / "data" / "x_train_final.csv"
TEST_FILE = ROOT / "data" / "x_test_final.csv"
LABELS_FILE = ROOT / "data" / "y_train_nrc.csv"
OUT_DIR = ROOT / "outputs"

TARGETS = {   # label column -> (lexicon mean in X, lexicon word sd in X)
    "valence_chunks_weighted_mean": ("nrc_V_mean", "nrc_V_std"),
    "arousal_chunks_weighted_mean": ("nrc_A_mean", "nrc_A_std"),
}
HITS = "nrc_hit_count_log"                   # log(1 + number of lexicon-matched words)
NON_FEATURES = {"id", "clean_text", "date", "source"}
LEXICON_PREFIXES = ("nrc_", "ctx_")          # families B and H: derived from NRC word scores
# Families D, E, I encode WHICH words a speech uses: the same words the lexicon scored. They can
# partly predict the lexicon's word-sampling noise, which breaks the blend's independence
# assumption. --no-embeddings drops them so the model sees only style, rhetoric and metadata.
EMBEDDING_PREFIXES = ("glove_", "tfidf_svd_", "char_tfidf_svd_")
SEED = 2026

# Classical gradient boosting: depth-limited trees (max depth 6, at most 2^6 = 64 leaves), a fixed
# learning rate, 80% row and column subsampling per tree, light L2 shrinkage. The number of trees
# is not fixed: early stopping picks it (training stops when the held-back RMSE has not improved
# for 100 rounds, and the best round is kept).
BASE_PARAMS = {
    "objective": "regression", "metric": "rmse", "learning_rate": 0.05,
    "max_depth": 6, "num_leaves": 63, "min_data_in_leaf": 20,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
    "seed": SEED, "verbosity": -1,
}


# ---------------------------------------------------------------------------------------------
# Step 1: loading
# ---------------------------------------------------------------------------------------------
def load_features(path: Path, sample: float | None) -> pd.DataFrame:
    """All columns except the raw text (large and unused), numeric ones as float32.

    With `sample`, each row is kept with that probability (fixed seed): a random subset spread over
    the whole file. The files are sorted by parliament, so "first N rows" would give one parliament.
    Skipped rows are never parsed, so memory stays small, but the whole file is still scanned.
    """
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in header if c != "clean_text"]
    dtypes = {c: "float32" for c in cols if c not in NON_FEATURES}
    skip = None
    if sample is not None:
        rng = np.random.default_rng(SEED)
        skip = lambda i: i > 0 and rng.random() > sample      # row 0 is the header: always kept
    df = pd.read_csv(path, usecols=cols, dtype=dtypes, skiprows=skip, low_memory=False)
    dates = pd.to_datetime(df["date"], errors="coerce")
    meta = pd.DataFrame({"year": (dates.dt.year + dates.dt.day_of_year / 366).astype("float32"),
                         "source_cat": df["source"].astype("category")}, index=df.index)
    return pd.concat([df, meta], axis=1)


def model_features(df: pd.DataFrame, no_embeddings: bool = False) -> list[str]:
    """Step 2: every input except identifiers, the labels themselves, and the NRC-derived families."""
    excluded = NON_FEATURES | set(TARGETS)
    dropped = LEXICON_PREFIXES + (EMBEDDING_PREFIXES if no_embeddings else ())
    return [c for c in df.columns if c not in excluded and not c.startswith(dropped)]


# ---------------------------------------------------------------------------------------------
# Noise model
# ---------------------------------------------------------------------------------------------
def word_variance(std: np.ndarray, n: np.ndarray) -> float:
    """sigma^2: pooled variance of single-word scores within a speech (needs >= 2 words)."""
    return float(np.nanmean(std[n >= 2] ** 2))


def spread_beyond_noise(resid: np.ndarray, n: np.ndarray, sigma2: float) -> float:
    """tau^2 = observed variance - average noise variance, all weighted by n (method of moments)."""
    observed = np.average(resid ** 2, weights=n)
    noise = np.average(sigma2 / n, weights=n)
    return max(float(observed - noise), 1e-8)


# ---------------------------------------------------------------------------------------------
# Training with progress output
# ---------------------------------------------------------------------------------------------
def progress(every: int, t0: float):
    """LightGBM callback: print round, validation RMSE and elapsed seconds every `every` rounds."""
    def _callback(env: lgb.callback.CallbackEnv) -> None:
        if (env.iteration + 1) % every == 0 and env.evaluation_result_list:
            _, _, rmse, _ = env.evaluation_result_list[0]
            print(f"      round {env.iteration + 1:5d}  valid RMSE {rmse:.5f}  "
                  f"{time.time() - t0:6.0f}s", flush=True)
    return _callback


def fit_lgbm(X: pd.DataFrame, y: np.ndarray, w: np.ndarray, params: dict, rounds: int,
             X_val: pd.DataFrame | None = None, y_val=None, w_val=None, every: int = 100):
    """Train one LightGBM model; with a validation set, stop early when it stops improving."""
    t0 = time.time()
    dtrain = lgb.Dataset(X, y, weight=w)
    if X_val is None:
        callbacks = [progress(every, t0)]
        valid = []
    else:
        valid = [lgb.Dataset(X_val, y_val, weight=w_val, reference=dtrain)]
        callbacks = [lgb.early_stopping(100, verbose=False), progress(every, t0)]
    model = lgb.train(params, dtrain, rounds, valid_sets=valid, callbacks=callbacks)
    return model, time.time() - t0


def weighted_r2(y: np.ndarray, pred: np.ndarray, w: np.ndarray) -> float:
    sse = np.sum(w * (y - pred) ** 2)
    sst = np.sum(w * (y - np.average(y, weights=w)) ** 2)
    return float(1 - sse / sst)


def run_target(name: str, train: pd.DataFrame, test: pd.DataFrame, feats: list[str],
               args: argparse.Namespace) -> tuple[pd.DataFrame, lgb.Booster, dict]:
    """Steps 3-5 for one target. Returns per-speech test results, the final model, run details."""
    mean_col, std_col = TARGETS[name]
    params = {**BASE_PARAMS, "num_threads": args.threads}
    if args.lr is not None:
        params["learning_rate"] = args.lr

    n_tr = np.expm1(train[HITS].to_numpy("float64"))
    keep = n_tr >= 1                                          # placeholders (no match) not used
    tr = train.loc[keep].reset_index(drop=True)
    n, y = n_tr[keep], tr[name].to_numpy("float64")
    sigma2 = word_variance(tr[std_col].to_numpy("float64"), n)
    tau2 = spread_beyond_noise(y - np.average(y, weights=n), n, sigma2)
    w = 1.0 / (tau2 + sigma2 / n)                             # reliability weights
    w /= w.mean()
    print(f"\n=== {name} ===")
    print(f"  {len(tr):,} training speeches with >= 1 match; word sd {sigma2 ** .5:.4f}, "
          f"between-speech sd {tau2 ** .5:.4f}")

    # Step 3a: K-fold cross-fitting -> out-of-fold predictions for every training speech.
    oof = np.zeros(len(tr))
    best_rounds = []
    folds = StratifiedKFold(args.folds, shuffle=True, random_state=SEED)
    rng = np.random.default_rng(SEED)
    for k, (fit_idx, oof_idx) in enumerate(folds.split(tr, tr["source"]), 1):
        stop = rng.random(len(fit_idx)) < 0.10                # early-stopping slice of this fold
        print(f"  fold {k}/{args.folds}: training on {(~stop).sum():,}, early stopping on "
              f"{stop.sum():,}, predicting {len(oof_idx):,}", flush=True)
        a, b = fit_idx[~stop], fit_idx[stop]
        model, secs = fit_lgbm(tr.loc[a, feats], y[a], w[a], params, args.rounds,
                               tr.loc[b, feats], y[b], w[b], every=args.every)
        oof[oof_idx] = np.clip(model.predict(tr.loc[oof_idx, feats],
                                             num_iteration=model.best_iteration), 0.0, 1.0)
        best_rounds.append(model.best_iteration)
        print(f"    done: best round {model.best_iteration}, fold R2 "
              f"{weighted_r2(y[oof_idx], oof[oof_idx], w[oof_idx]):.3f}, {secs:.0f}s", flush=True)

    # Step 4: blend parameters from out-of-fold residuals.
    tau2_r = spread_beyond_noise(y - oof, n, sigma2)
    print(f"  OOF model R2 (weighted) {weighted_r2(y, oof, w):.3f}; "
          f"true-tone sd around the model {tau2_r ** .5:.4f}")
    for src, g in tr.groupby("source").indices.items():
        print(f"    {src:12s} OOF R2 {weighted_r2(y[g], oof[g], w[g]):.3f}")

    # Step 3b: final model on all training speeches, with the average best number of rounds.
    rounds = int(np.mean(best_rounds))
    print(f"  final model on all {len(tr):,} speeches, {rounds} rounds", flush=True)
    final, secs = fit_lgbm(tr[feats], y, w, params, rounds, every=args.every)
    print(f"    done in {secs:.0f}s")

    # Step 5: blend on test.
    n_te = np.expm1(test[HITS].to_numpy("float64"))
    lexicon = test[mean_col].to_numpy("float64")
    # Trees can extrapolate slightly past the edges of the 0-1 scale on unusual speeches: clip.
    # The blend is then a weighted average of two values in [0, 1], so it stays in [0, 1] too.
    y_hat = np.clip(final.predict(test[feats]), 0.0, 1.0)
    with np.errstate(divide="ignore"):
        weight = np.where(n_te >= 1, tau2_r / (tau2_r + sigma2 / np.maximum(n_te, 1)), 0.0)
    blend = y_hat + weight * (lexicon - y_hat)
    results = pd.DataFrame({f"{name}__lexicon": lexicon, f"{name}__model": y_hat,
                            f"{name}__weight": weight, f"{name}__blend": blend})
    info = {
        "training_speeches": int(len(tr)), "word_sd": sigma2 ** .5, "between_speech_sd": tau2 ** .5,
        "true_tone_sd_around_model": tau2_r ** .5, "fold_best_rounds": best_rounds,
        "final_rounds": rounds, "oof_r2": weighted_r2(y, oof, w),
        "oof_r2_by_source": {s: weighted_r2(y[g], oof[g], w[g])
                             for s, g in tr.groupby("source").indices.items()},
    }
    return results, final, info


# ---------------------------------------------------------------------------------------------
# Step 6: checks
# ---------------------------------------------------------------------------------------------
def report(res: pd.DataFrame, test: pd.DataFrame) -> None:
    for name in TARGETS:
        lex, blend, wt = (res[f"{name}__{k}"] for k in ("lexicon", "blend", "weight"))
        print(f"\n--- test checks: {name} ---")
        print(f"  weight on own lexicon score: median {wt.median():.2f}, "
              f"share below 0.5 {(wt < 0.5).mean():.1%}, no match {(wt == 0).mean():.1%}")
        print(f"  corr(blend, lexicon) {np.corrcoef(blend, lex)[0, 1]:.3f}; "
              f"mean |blend - lexicon| {np.abs(blend - lex).mean():.4f}")
        print(res[[f"{name}__lexicon", f"{name}__model", f"{name}__blend"]]
              .describe().T[["mean", "std", "min", "50%", "max"]].round(3).to_string())
        by_src = pd.DataFrame({"lexicon": lex.values, "blend": blend.values, "weight": wt.values,
                               "source": test["source"].values})
        summary = by_src.groupby("source").agg(
            lexicon_mean=("lexicon", "mean"), blend_mean=("blend", "mean"),
            median_weight=("weight", "median"), speeches=("weight", "size"))
        print(summary.round(4).to_string())
    assert np.isfinite(res.filter(like="__blend").to_numpy()).all(), "non-finite blended values"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=float, default=None,
                        help="random fraction of rows to read from each file, e.g. 0.05 (trials only)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--lr", type=float, default=None, help="override the learning rate")
    parser.add_argument("--rounds", type=int, default=3000, help="max boosting rounds")
    parser.add_argument("--every", type=int, default=100, help="print progress every N rounds")
    parser.add_argument("--threads", type=int, default=0, help="0 = all CPU cores")
    parser.add_argument("--no-embeddings", action="store_true", help="drop GloVe / TF-IDF inputs")
    args = parser.parse_args()

    t0 = time.time()
    train = load_features(TRAIN_FILE, args.sample)
    labels = pd.read_csv(LABELS_FILE)
    train = train.merge(labels, on="id", how="inner", validate="one_to_one")
    assert len(train) == len(labels) or args.sample, "some labels did not match a train row"
    test = load_features(TEST_FILE, args.sample)
    feats = model_features(train, args.no_embeddings)
    dropped = "nrc_/ctx_" + (", GloVe/TF-IDF" if args.no_embeddings else "")
    print(f"Loaded train {train.shape}, test {test.shape}, {len(feats)} model inputs "
          f"(no {dropped}) in {time.time() - t0:.0f}s")

    runs = {name: run_target(name, train, test, feats, args) for name in TARGETS}
    res = pd.concat([r[0] for r in runs.values()], axis=1)
    report(res, test)

    # Save the run: one folder named after the variant, the data used, and the time.
    variant = "no_embeddings" if args.no_embeddings else "with_embeddings"
    data = f"sample{args.sample * 100:g}pct" if args.sample else "full"
    run_dir = OUT_DIR / f"blend_{variant}_{data}_{datetime.now():%Y%m%d_%H%M}"
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, (_, model, _) in runs.items():
        short = name.split("_")[0]                                  # valence / arousal
        model.save_model(str(run_dir / f"model_{short}.txt"))
    run_info = {
        "command": vars(args), "params": BASE_PARAMS, "n_inputs": len(feats), "inputs": feats,
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "targets": {name: info for name, (_, _, info) in runs.items()},
    }
    (run_dir / "run_info.json").write_text(json.dumps(run_info, indent=2, default=str))
    pd.concat([test[["id"]].reset_index(drop=True), res], axis=1).to_csv(
        run_dir / "test_predictions.csv", index=False)
    print(f"\nSaved models, run_info.json and test_predictions.csv (not a submission) to "
          f"{run_dir.relative_to(ROOT)}. Total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
