"""Predict valence and arousal for every test speech with a saved blend.py run (no retraining).

HOW TO RUN (from the repo root, with the .venv active):
    python src/predict_test.py --run outputs/blend_no_embeddings_full_20261128_1155
    python src/predict_test.py --run outputs/blend_no_embeddings_full_20261128_1155 --kind blend

What it does
------------
1. Reads the run folder written by src/blend.py: model_valence.txt, model_arousal.txt, and
   run_info.json (the model's input columns and the noise estimates).
2. Loads data/x_test_final.csv with exactly the same preprocessing as training (year, parliament).
3. Predicts with the saved models, clipped to [0, 1].
     --kind model  the model's prediction alone (default)
     --kind blend  model prediction combined with the speech's own lexicon score:
                   blend = model + w * (lexicon - model),  w = tau_r^2 / (tau_r^2 + sigma^2 / n)
                   with sigma and tau_r read from run_info.json, n = lexicon-matched words
4. Puts the rows in the same order as data/y_test_zero.csv (matched by id), checks that every id
   has a value in [0, 1], and writes <run folder>/y_test_<kind>.csv with the template's columns:
       id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean
5. If the run saved test_predictions.csv, confirms the new predictions match it.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from blend import HITS, ROOT, TARGETS, TEST_FILE, load_features

TEMPLATE_FILE = ROOT / "data" / "y_test_zero.csv"


def predict(test: pd.DataFrame, run_dir: Path, info: dict, kind: str) -> pd.DataFrame:
    """One column per target, in the order of `test`."""
    out = pd.DataFrame({"id": test["id"].to_numpy()})
    n = np.expm1(test[HITS].to_numpy("float64"))
    for name, (mean_col, _) in TARGETS.items():
        short = name.split("_")[0]                                   # valence / arousal
        model = lgb.Booster(model_file=str(run_dir / f"model_{short}.txt"))
        y_hat = np.clip(model.predict(test[info["inputs"]]), 0.0, 1.0)
        if kind == "blend":
            sigma2 = info["targets"][name]["word_sd"] ** 2
            tau2_r = info["targets"][name]["true_tone_sd_around_model"] ** 2
            with np.errstate(divide="ignore"):
                w = np.where(n >= 1, tau2_r / (tau2_r + sigma2 / np.maximum(n, 1)), 0.0)
            y_hat = y_hat + w * (test[mean_col].to_numpy("float64") - y_hat)
        out[name] = y_hat
        print(f"  {name}: mean {y_hat.mean():.4f}, sd {y_hat.std():.4f}, "
              f"min {y_hat.min():.4f}, max {y_hat.max():.4f}")
    return out


def consistency_check(pred: pd.DataFrame, run_dir: Path, kind: str) -> None:
    """Compare with the per-speech results blend.py saved at the end of training."""
    saved_file = run_dir / "test_predictions.csv"
    if not saved_file.exists():
        return
    saved = pd.read_csv(saved_file)
    merged = pred.merge(saved, on="id", how="inner")
    for name in TARGETS:
        diff = np.abs(merged[name] - merged[f"{name}__{kind}"]).max()
        status = "OK" if diff < 1e-6 else "MISMATCH"
        print(f"  check vs. training run ({name}): max difference {diff:.2e} {status}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="folder written by src/blend.py")
    parser.add_argument("--kind", choices=["model", "blend"], default="model")
    args = parser.parse_args()

    t0 = time.time()
    run_dir = args.run if args.run.is_absolute() else ROOT / args.run
    info = json.loads((run_dir / "run_info.json").read_text())
    test = load_features(TEST_FILE, sample=None)
    print(f"Loaded {len(test):,} test speeches in {time.time() - t0:.0f}s; predicting ({args.kind})")
    pred = predict(test, run_dir, info, args.kind)

    # Same rows, order and columns as the template; refuse to write anything incomplete.
    template = pd.read_csv(TEMPLATE_FILE)
    out = template[["id"]].merge(pred, on="id", how="left")
    assert list(out.columns) == list(template.columns), "columns differ from the template"
    values = out[list(TARGETS)].to_numpy()
    assert np.isfinite(values).all(), f"{(~np.isfinite(values)).any(axis=1).sum()} ids without prediction"
    assert ((values >= 0) & (values <= 1)).all(), "predictions outside [0, 1]"
    consistency_check(pred, run_dir, args.kind)

    path = run_dir / f"y_test_{args.kind}.csv"
    # Unix line endings, like the template: the leaderboard parser rejects Windows "\r\n" endings.
    out.to_csv(path, index=False, lineterminator="\n")
    print(f"Wrote {len(out):,} rows to {path.relative_to(ROOT)} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
