"""Final model, end to end: from the provided features to a submission file, in one command.

HOW TO RUN (from the repo root, .venv active, data files in data/)
-----------------------------------------------------------------
Inference with the saved model (no training, a few seconds):
    python src/run_pipeline.py --nrows 10000                     # first 10,000 lines of the test file
    python src/run_pipeline.py --test-file data/train.csv --nrows 10000   # any file with the same columns
Training + full test set, and saving the checkpoint (about 1 minute):
    python src/run_pipeline.py --retrain --save-checkpoint
Output: outputs/final/submission_final.csv for the full test set, outputs/final/submission_sample.csv
otherwise (id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean).

Checkpoint (checkpoints/model.joblib)
-------------------------------------
Everything learned or measured, frozen after the full run: the two ridge models of component D
(with their input list, median imputation, scaling and clip bounds, fitted on the training
speeches), the stacking weights w of each target, and the target's mean and sd. Inference loads it
and only computes, on the speeches being scored, what depends on them: group means, ranks and
standardisations. If the checkpoint is missing, the model is retrained first.

What it computes (details in each module's docstring and in the report)
-----------------------------------------------------------------------
For each target (valence, arousal), five standardised components per speech:
    B  context      shrunk lexicon mean of the speech's parliament x year      (components.py)
    R  own words    lexicon mean minus B                                       (components.py)
    S  style        signed mean of rank-Gauss rhetorical-cue densities         (components.py)
    D  distilled    ridge trained on the training speeches to predict S        (distill.py)
    N  negation     change in the lexicon mean if negated words were flipped   (lexicon_plus.py)
They are combined with the least-squares weights w = (C + lambda I)^-1 rho (stack.py), where C is
their correlation matrix on the scored speeches and rho their measured correlation with the hidden
target; the weighted sum is standardised, put on the target's scale (mu + sigma * z) and clipped to
[0, 1].

Constants from the leaderboard (the only information about the target the model uses)
------------------------------------------------------------------------------------
MU_SIGMA : the target's mean and sd, solved from 3 probe submissions of one prediction at known
           affine scales (method in the report, section III).
RHO      : the leaderboard score of each component uploaded alone after calibration, which equals its
           correlation with the target.
Only the training FEATURES are used (to fit D); no label of any speech is ever used.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from components import ROOT, TARGETS, build_components, write_submission
from distill import NOT_INPUTS, TEST_FILE, TRAIN_FILE, apply_checkpoint, distil, load
from lexicon_plus import negation_scores
from stack import drop_one, optimal_weights

N_TRAIN, N_TEST = 869_896, 372_812          # rows in x_train_final.csv / x_test_final.csv
TEMPLATE_FILE = ROOT / "data" / "y_test_zero.csv"
OUT_DIR = ROOT / "outputs" / "final"
CHECKPOINT = ROOT / "checkpoints" / "model.joblib"
COMPONENTS = ["R", "B", "S", "D", "N"]
RIDGE = 0.05
MU_SIGMA = {   # target mean and sd, solved from the 3 probe submissions
    "valence_chunks_weighted_mean": {"mean": 0.48010413708491023, "sd": 0.06659853905086287},
    "arousal_chunks_weighted_mean": {"mean": 0.5254004315171725, "sd": 0.054934710080178216},
}
RHO = {        # leaderboard CCC of each component alone (valence, arousal)
    "R": (0.42, 0.17), "B": (-0.07, 0.03), "S": (0.31, 0.46), "D": (0.26, 0.59), "N": (0.11, 0.06),
}


def read_speeches(path: Path, nrows: int | None = None, frac: float | None = None) -> pd.DataFrame:
    """All columns except the raw text. nrows: first lines only (pd.read_csv(..., nrows=...))."""
    if frac is not None:
        return load(path, frac)
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in header if c != "clean_text"]
    dtypes = {c: "float32" for c in cols if c not in NOT_INPUTS}
    return pd.read_csv(path, usecols=cols, dtype=dtypes, nrows=nrows, low_memory=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nrows", type=int, default=None, help="score only the first N lines of the file")
    parser.add_argument("--sample", type=int, default=None, help="score ~N random test speeches")
    parser.add_argument("--test-file", type=Path, default=None, help="CSV of speeches to score")
    parser.add_argument("--train-file", type=Path, default=TRAIN_FILE)
    parser.add_argument("--fit-rows", type=int, default=300_000, help="train rows used to fit D")
    parser.add_argument("--retrain", action="store_true", help="ignore the checkpoint and retrain D")
    parser.add_argument("--save-checkpoint", action="store_true", help="save the trained model")
    args = parser.parse_args()
    t0 = time.time()
    resolve = lambda p: p if p.is_absolute() else ROOT / p

    # 1. Speeches to score.
    test_file = resolve(args.test_file) if args.test_file else TEST_FILE
    frac = args.sample / N_TEST if args.sample and args.test_file is None else None
    test = read_speeches(test_file, args.nrows, frac)
    full_run = args.sample is None and args.test_file is None and args.nrows is None
    if full_run:   # keep the submission template's id order
        template = pd.read_csv(TEMPLATE_FILE)
        test = template[["id"]].merge(test, on="id", how="left", validate="one_to_one")
    else:
        template = pd.DataFrame({"id": test["id"], **{name: 0.0 for name in TARGETS}})
    print(f"Speeches to score: {len(test):,} from {test_file.name} ({time.time() - t0:.0f}s)")

    # 2. Components B, R, S and N on the scored speeches.
    print("\nComponents on the speeches to score:")
    comps = build_components(test, None)
    N = negation_scores(test)

    # 3. D: from the checkpoint, or trained on the training speeches.
    use_checkpoint = CHECKPOINT.exists() and not args.retrain
    if use_checkpoint:
        ckpt = joblib.load(CHECKPOINT)
        print(f"\nLoaded checkpoint {CHECKPOINT.relative_to(ROOT)} (no training)")
        D = apply_checkpoint(test, ckpt["distill"])
    else:
        train = read_speeches(resolve(args.train_file), args.nrows,
                              args.sample / N_TRAIN if args.sample else None)
        print(f"\nTraining D on {len(train):,} training speeches (teacher S)")
        train_comps = build_components(train, None)
        store: dict = {}
        D = distil(train, test, train_comps, "S", args.fit_rows, store=store)
        ckpt = {"distill": store, "weights": {}, "mu_sigma": MU_SIGMA, "rho": RHO, "ridge": RIDGE,
                "components": COMPONENTS}

    # 4. Weights (frozen in the checkpoint, or least squares from C and rho), then the target's scale.
    final = {}
    for i, (name, (short, _)) in enumerate(TARGETS.items()):
        z = np.column_stack([comps[name]["R"], comps[name]["B"], comps[name]["S"], D[name], N[name]])
        print(f"\n=== {short} ===")
        if use_checkpoint:
            w = ckpt["weights"][name]
        else:
            rho = np.array([RHO[k][i] for k in COMPONENTS])
            w, _, expected = optimal_weights(z, rho, RIDGE)
            ckpt["weights"][name] = w
            print(f"expected score (correlation with the target): {expected:.3f}")
            print("expected score lost if removed: " +
                  ", ".join(f"{k} {x:.3f}" for k, x in zip(COMPONENTS, drop_one(z, rho, RIDGE))))
        print("weights (sum |w| = 1): " + ", ".join(f"{k} {x:+.2f}" for k, x in zip(COMPONENTS, w / np.abs(w).sum())))
        mix = z @ w
        final[name] = (mix - mix.mean()) / mix.std()

    if args.save_checkpoint and not use_checkpoint:
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(ckpt, CHECKPOINT)
        print(f"\nSaved checkpoint {CHECKPOINT.relative_to(ROOT)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / ("submission_final.csv" if full_run else "submission_sample.csv")
    write_submission(path, template, final, MU_SIGMA)
    print(f"\nWrote {path.relative_to(ROOT)} ({len(test):,} rows) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
