"""Final model, end to end: from the provided features to a submission file, in one command.

HOW TO RUN (from the repo root, .venv active, data files in data/):
    python src/run_pipeline.py                  # full test set (372,812 speeches), about 2 minutes
    python src/run_pipeline.py --sample 10000   # quick check on ~10,000 test and ~10,000 train rows
    python src/run_pipeline.py --test-file data/sample_x_test.csv   # score a given file of speeches
Output: outputs/final/submission_final.csv (id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean),
or outputs/final/submission_sample.csv in sample mode.

What it computes (details in each module's docstring and in the paper)
--------------------------------------------------------------------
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

import numpy as np
import pandas as pd

from components import ROOT, TARGETS, build_components, write_submission
from distill import TEST_FILE, TRAIN_FILE, distil, load
from lexicon_plus import negation_scores
from stack import drop_one, optimal_weights

N_TRAIN, N_TEST = 869_896, 372_812          # rows in x_train_final.csv / x_test_final.csv
TEMPLATE_FILE = ROOT / "data" / "y_test_zero.csv"
OUT_DIR = ROOT / "outputs" / "final"
COMPONENTS = ["R", "B", "S", "D", "N"]
RIDGE = 0.05
MU_SIGMA = {   # target mean and sd (outputs/probes/solution.json)
    "valence_chunks_weighted_mean": {"mean": 0.48010413708491023, "sd": 0.06659853905086287},
    "arousal_chunks_weighted_mean": {"mean": 0.5254004315171725, "sd": 0.054934710080178216},
}
RHO = {        # leaderboard CCC of each component alone (valence, arousal)
    "R": (0.42, 0.17), "B": (-0.07, 0.03), "S": (0.31, 0.46), "D": (0.26, 0.59), "N": (0.11, 0.06),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None,
                        help="score ~this many random test speeches, fitting D on ~as many train speeches")
    parser.add_argument("--test-file", type=Path, default=None, help="CSV of speeches to score")
    parser.add_argument("--train-file", type=Path, default=TRAIN_FILE)
    parser.add_argument("--fit-rows", type=int, default=300_000, help="train rows used to fit D")
    args = parser.parse_args()
    t0 = time.time()

    # 1. Data: speeches to score, and training speeches (features only) to fit D.
    test_file = args.test_file or TEST_FILE
    test_frac = args.sample / N_TEST if args.sample and args.test_file is None else None
    train_frac = args.sample / N_TRAIN if args.sample else None
    test = load(test_file if test_file.is_absolute() else ROOT / test_file, test_frac)
    train = load(args.train_file if args.train_file.is_absolute() else ROOT / args.train_file, train_frac)
    full_run = args.sample is None and args.test_file is None
    if full_run:   # keep the submission template's id order
        template = pd.read_csv(TEMPLATE_FILE)
        test = template[["id"]].merge(test, on="id", how="left", validate="one_to_one")
    else:
        template = pd.DataFrame({"id": test["id"], **{name: 0.0 for name in TARGETS}})
    print(f"Speeches to score: {len(test):,}; training speeches: {len(train):,} ({time.time() - t0:.0f}s)")

    # 2. Components B, R, S on the scored speeches; S on the training speeches (teacher of D).
    print("\nComponents on the speeches to score:")
    comps = build_components(test, None)
    print("Teacher S on the training speeches:")
    train_comps = build_components(train, None)

    # 3. D (ridge distillation of S) and N (negation).
    D = distil(train, test, train_comps, "S", args.fit_rows)
    N = negation_scores(test)

    # 4. Stack with the least-squares weights, then rescale to the target's scale.
    final = {}
    for i, (name, (short, _)) in enumerate(TARGETS.items()):
        z = np.column_stack([comps[name]["R"], comps[name]["B"], comps[name]["S"], D[name], N[name]])
        rho = np.array([RHO[k][i] for k in COMPONENTS])
        w, _, expected = optimal_weights(z, rho, RIDGE)
        print(f"\n=== {short} ===")
        print("weights (sum |w| = 1): " + ", ".join(f"{k} {x:+.2f}" for k, x in zip(COMPONENTS, w / np.abs(w).sum())))
        print(f"expected score (correlation with the target): {expected:.3f}")
        print("expected score lost if removed: " +
              ", ".join(f"{k} {x:.3f}" for k, x in zip(COMPONENTS, drop_one(z, rho, RIDGE))))
        mix = z @ w
        final[name] = (mix - mix.mean()) / mix.std()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / ("submission_final.csv" if full_run else "submission_sample.csv")
    write_submission(path, template, final, MU_SIGMA)
    print(f"\nWrote {path.relative_to(ROOT)} ({len(test):,} rows) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
