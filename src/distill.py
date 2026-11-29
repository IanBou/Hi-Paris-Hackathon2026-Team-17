"""Our "lexicon + model" idea with a better teacher: a model learns the target-validated score.

HOW TO RUN (from the repo root, .venv active, after solve_scale.py wrote solution.json):
    python src/distill.py --teacher S          # model learns the style index S (default)
    python src/distill.py --teacher stack      # model learns the R/B/S mix
    python src/distill.py --teacher S --sample 0.1     # quick trial
Then upload outputs/probes/comp_D_<teacher>.csv, note its valence and arousal scores, and stack.
The final model uses teacher S (D scored 0.26 / 0.59). src/run_pipeline.py runs everything at once.

Why
---
The earlier model learned to predict the NRC lexicon score, so the "rest" it supplied was whatever
predicts NRC tone, not the hidden target: for arousal NRC is a poor teacher (0.18). The teammate's
components were MEASURED against the target: R (lexicon within parliament x year) 0.42 / 0.17,
B (parliament x year average) -0.07 / 0.03, S (style index, no emotion dictionary) 0.31 / 0.46.
Here the model learns one of those as its label instead:
  * teacher S     : all non-lexicon features, embeddings included, learn the style dimension.
                    S is built from sparse counts (zero for most speeches); the model can produce a
                    dense version that generalises beyond its hand-picked word lists.
  * teacher stack : the model learns the R/B/S mix (weights from the measured correlations, as in
                    stack.py), i.e. the best label-free score we have.
The model never sees the lexicon (nrc_, ctx_) nor year / parliament, and its test predictions are
centred within parliament x year (like component M), so it cannot bring back the wrong-way
between-group signal (B < 0).

Steps
-----
1. Teacher on TRAIN: components.build_components applied to the training speeches.
2. Ridge regression (standardised inputs, penalty by cross-validation) on a random subset of train
   (--fit-rows; a few hundred inputs need far fewer rows than 870k).
3. Test: inputs clipped to the training range (extrapolation guard), predict, centre within
   parliament x year, standardise -> component D.
4. Write comp_D_<teacher>.csv (calibrated, ready to upload) and add D to
   outputs/probes/components_test.csv so stack.py can mix it with R, B, S.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from components import (PROBE_DIR, ROOT, TARGETS, TEMPLATE_FILE, build_components, shrunk_group_mean,
                        standardise, write_submission)
from stack import optimal_weights

TRAIN_FILE = ROOT / "data" / "x_train_final.csv"
TEST_FILE = ROOT / "data" / "x_test_final.csv"
EXCLUDED_PREFIXES = ("nrc_", "ctx_")
NOT_INPUTS = {"id", "clean_text", "date", "source"}
MEASURED = {  # leaderboard-measured correlations of the teammate's components (valence, arousal)
    "R": (0.42, 0.17), "B": (-0.07, 0.03), "S": (0.31, 0.46),
}
SEED = 2026


def load(path: Path, sample: float | None) -> pd.DataFrame:
    """All columns except the raw text; numeric as float32; optional random row sample."""
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in header if c != "clean_text"]
    dtypes = {c: "float32" for c in cols if c not in NOT_INPUTS}
    skip = None
    if sample is not None:
        rng = np.random.default_rng(SEED)
        skip = lambda i: i > 0 and rng.random() > sample
    return pd.read_csv(path, usecols=cols, dtype=dtypes, skiprows=skip, low_memory=False)


def inputs(df: pd.DataFrame) -> list[str]:
    """Non-lexicon features, embeddings included; no year / parliament."""
    return [c for c in df.columns if c not in NOT_INPUTS and not c.startswith(EXCLUDED_PREFIXES)
            and df[c].dtype != object]


def teacher(train_comps: dict, name: str, short: str, kind: str) -> np.ndarray:
    """Label for the model on train: S alone, or the R/B/S mix with stack.py's weights."""
    if kind == "S":
        return train_comps[name]["S"]
    names = ["R", "B", "S"]
    z = np.column_stack([train_comps[name][k] for k in names])
    rho = np.array([MEASURED[k][0 if short == "valence" else 1] for k in names])
    w, _, expected = optimal_weights(z, rho, ridge=0.05)
    print(f"  teacher weights R/B/S: {np.round(w / np.abs(w).sum(), 2)} (expected corr {expected:.3f})")
    return standardise(z @ w)


def apply_checkpoint(test: pd.DataFrame, store: dict) -> dict[str, np.ndarray]:
    """D for `test` from saved models (no training): clip inputs, predict, centre, standardise."""
    X_test = test[store["features"]].clip(lower=store["low"], upper=store["high"], axis=1)
    source = test["source"].astype(str).to_numpy()
    year = pd.to_datetime(test["date"], errors="coerce").dt.year.fillna(-1).astype(int).to_numpy()
    D = {}
    for name, model in store["models"].items():
        pred = model.predict(X_test)
        pred = pred - shrunk_group_mean(pred, np.ones_like(pred), source, year)
        D[name] = standardise(pred)
    return D


def distil(train: pd.DataFrame, test: pd.DataFrame, train_comps: dict, kind: str = "S",
           fit_rows: int = 300_000, test_comps: dict | None = None,
           store: dict | None = None) -> dict[str, np.ndarray]:
    """Train the ridge on `train` to predict the teacher, predict `test`, centre within
    parliament x year and standardise. Returns {target column: standardised D}.
    If `store` is a dict, the fitted models, input list and clip bounds are saved into it
    (used by run_pipeline.py to write the model checkpoint)."""
    feats = inputs(train)
    rng = np.random.default_rng(SEED)
    fit = rng.choice(len(train), min(fit_rows, len(train)), replace=False)
    low, high = train[feats].quantile(0.005), train[feats].quantile(0.995)
    X_test = test[feats].clip(lower=low, upper=high, axis=1)     # extrapolation guard
    source = test["source"].astype(str).to_numpy()
    year = pd.to_datetime(test["date"], errors="coerce").dt.year.fillna(-1).astype(int).to_numpy()

    if store is not None:
        store.update({"features": feats, "low": low, "high": high, "models": {}})
    D = {}
    for name, (short, _) in TARGETS.items():
        print(f"\n=== D, {short} (teacher: {kind}, {len(feats)} inputs, {len(fit):,} training rows) ===")
        y = teacher(train_comps, name, short, kind)
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              RidgeCV(alphas=np.logspace(-1, 3, 9)))
        model.fit(train[feats].iloc[fit], y[fit])
        holdout = np.setdiff1d(np.arange(len(train)), fit)[:200_000]
        if len(holdout) > 1:
            r = np.corrcoef(model.predict(train[feats].iloc[holdout]), y[holdout])[0, 1]
            print(f"  corr(model, teacher) on held-out train speeches: {r:.3f}")
        if store is not None:
            store["models"][name] = model
        pred = model.predict(X_test)
        pred = pred - shrunk_group_mean(pred, np.ones_like(pred), source, year)   # centre in group
        D[name] = standardise(pred)
        if test_comps is not None:
            for k in ("R", "S", "B"):
                print(f"  corr(D, {k}) on test: {np.corrcoef(D[name], test_comps[name][k])[0, 1]:.3f}")
    return D


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", choices=["S", "stack"], default="S")
    parser.add_argument("--sample", type=float, default=None, help="random fraction of rows (trials)")
    parser.add_argument("--fit-rows", type=int, default=300_000, help="train rows used to fit the ridge")
    args = parser.parse_args()

    t0 = time.time()
    train = load(TRAIN_FILE, args.sample)
    template = pd.read_csv(TEMPLATE_FILE)
    test = template[["id"]].merge(load(TEST_FILE, args.sample), on="id", how="inner")
    print(f"Loaded train {train.shape}, test {test.shape} in {time.time() - t0:.0f}s")

    print("Teacher components on train:")
    train_comps = build_components(train, None)
    print("Components on test:")
    test_comps = build_components(test, None)
    D = distil(train, test, train_comps, args.teacher, args.fit_rows, test_comps)

    if args.sample:
        print("\nSample run: no files written.")
        return
    solution = json.loads((PROBE_DIR / "solution.json").read_text())
    path = PROBE_DIR / f"comp_D_{args.teacher}.csv"
    write_submission(path, template, D, solution)
    print(f"\nWrote {path.relative_to(ROOT)} (upload to measure D)")

    # Components table for stack.py (tag "test"): R, B, S, ... plus D.
    table = test[["id"]].copy()
    for name, (short, _) in TARGETS.items():
        for k, v in test_comps[name].items():
            table[f"{short}_{k}"] = v
        table[f"{short}_D"] = D[name]
    table.to_csv(PROBE_DIR / "components_test.csv", index=False)
    print(f"Wrote {(PROBE_DIR / 'components_test.csv').relative_to(ROOT)} (for stack.py). "
          f"Total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
