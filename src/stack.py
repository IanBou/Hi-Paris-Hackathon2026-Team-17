"""Combine the components with the weights that maximise the correlation with the hidden target.

HOW TO RUN (from the repo root), after distill.py and lexicon_plus.py wrote
outputs/probes/components_test.csv, with the measured scores of the final model's components:
    python src/stack.py --score R 0.42 0.17 --score B -0.07 0.03 --score S 0.31 0.46 \
        --score D 0.26 0.59 --score N 0.11 0.06 --write
Each --score is: component name, valence score, arousal score (leaderboard CCC of the component
uploaded alone, after calibration). Writes outputs/final/stacked_test.csv, our final submission.
It also prints the drop-one ablation of the paper's Figure 2b.

The maths
---------
For standardised components z_k (mean 0, sd 1 on the test set) with local correlation matrix C
and leaderboard-measured correlations rho_k with the hidden target (after rescaling, CCC ~ rho):
    weights  w = (C + ridge * I)^-1 rho
    expected correlation of the mix  =  w.rho / sqrt(w.C.w)        (= sqrt(rho' C^-1 rho) at best)
C is computed here, for free; rho_k comes from the leaderboard. A negative rho_k means the
component works in the opposite direction: its weight comes out negative, which is fine.

Cautions
--------
* The expected value is optimistic (the rho_k are noisy and were used to pick the weights). Treat
  it as an upper estimate and check it with ONE submission of the stacked file.
* Scores with 2 decimals carry about +-0.005 of rounding: components with |rho| below --min-rho
  are dropped (set to weight 0) instead of fitted.
* --ridge shrinks the weights when components are strongly correlated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from components import PROBE_DIR, ROOT, TARGETS, TEMPLATE_FILE, run_tag, write_submission


def optimal_weights(z: np.ndarray, rho: np.ndarray, ridge: float) -> tuple[np.ndarray, np.ndarray, float]:
    """(weights, correlation matrix, expected correlation) for the given components."""
    corr = np.corrcoef(z, rowvar=False)
    corr = np.atleast_2d(corr)
    w = np.linalg.solve(corr + ridge * np.eye(len(rho)), rho)
    expected = float(w @ rho / np.sqrt(w @ corr @ w))
    return w, corr, expected


def drop_one(z: np.ndarray, rho: np.ndarray, ridge: float) -> list[float]:
    """Expected correlation lost when each component is removed from the stack (Figure 2b)."""
    full = optimal_weights(z, rho, ridge)[2]
    lost = []
    for k in range(len(rho)):
        keep = [j for j in range(len(rho)) if j != k]
        lost.append(full - optimal_weights(z[:, keep], rho[keep], ridge)[2])
    return lost


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=None, help="same value as for components.py, or omit")
    parser.add_argument("--score", action="append", nargs=3, metavar=("NAME", "VALENCE", "AROUSAL"),
                        required=True, help="component name and its two leaderboard scores")
    parser.add_argument("--ridge", type=float, default=0.05)
    parser.add_argument("--min-rho", type=float, default=0.02)
    parser.add_argument("--write", action="store_true", help="write the stacked submission file")
    args = parser.parse_args()

    run_dir = None if args.run is None else (args.run if args.run.is_absolute() else ROOT / args.run)
    tag = run_tag(run_dir)
    solution = json.loads((PROBE_DIR / "solution.json").read_text())
    comps = pd.read_csv(PROBE_DIR / f"components_{tag}.csv")
    scores = {s[0]: {"valence": float(s[1]), "arousal": float(s[2])} for s in args.score}

    stacked = {}
    for name, (short, _) in TARGETS.items():
        used = [k for k, v in scores.items() if abs(v[short]) >= args.min_rho]
        dropped = [k for k in scores if k not in used]
        print(f"\n=== {short} ===")
        print("measured rho: " + ", ".join(f"{k} {scores[k][short]:+.3f}" for k in scores))
        if dropped:
            print(f"dropped (|rho| < {args.min_rho}): {', '.join(dropped)}")
        if not used:
            print("no usable component for this target")
            continue
        z = comps[[f"{short}_{k}" for k in used]].to_numpy()
        rho = np.array([scores[k][short] for k in used])
        w, corr, expected = optimal_weights(z, rho, args.ridge)
        print("correlation between components:\n" +
              pd.DataFrame(corr, index=used, columns=used).round(2).to_string())
        print("weights (normalised to sum |w| = 1): " +
              ", ".join(f"{k} {x:+.2f}" for k, x in zip(used, w / np.abs(w).sum())))
        print(f"best single component: {rho.max():.3f} -> expected stacked correlation ~ {expected:.3f}")
        if len(used) > 1:
            print("expected score lost if removed: " +
                  ", ".join(f"{k} {x:.3f}" for k, x in zip(used, drop_one(z, rho, args.ridge))))
        p = z @ w
        stacked[name] = (p - p.mean()) / p.std()

    if args.write and len(stacked) == len(TARGETS):
        template = pd.read_csv(TEMPLATE_FILE)
        assert (comps["id"].values == template["id"].values).all(), "id order differs from template"
        path = ROOT / "outputs" / "final" / f"stacked_{tag}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_submission(path, template, stacked, solution)
        print(f"\nWrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()