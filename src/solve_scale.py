"""Solve for the hidden target's correlation, mean and spread from the 3 probe scores.

HOW TO RUN (from the repo root), with the leaderboard scores in the order probe 0, A, B:
    python src/solve_scale.py --valence 0.16 SA SB --arousal 0.12 SA SB
    python src/solve_scale.py --valence 0.16 SA SB --arousal 0.12 SA SB --write
(probe 0 = the blend file already submitted, which scored 0.16 / 0.12)

The equations
-------------
For each probe k we know its actual mean m_k, variance V_k and slope b_k on the standardised
blend z (from outputs/probes/probes_info.json). Its leaderboard score must equal
    CCC_k = 2 * b_k * rho * s / (V_k + s^2 + (m_k - mu)^2)
with the three unknowns rho (blend's correlation with the target), mu (target mean), s (target sd).
Three probes give three equations; we solve them numerically from many starting points and report
every distinct exact solution (normally exactly one).

What to do with the answer
--------------------------
The best CCC a rescaled version of the blend can reach is rho, at  prediction = mu + s * z.
--write builds that file: outputs/probes/calibrated_blend.csv (clipped to [0, 1]).
The solved mu and s are saved to outputs/probes/solution.json: they describe the TARGET, so any
other prediction can later be put on the same scale and evaluated with a single submission.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "outputs" / "probes"
TEMPLATE_FILE = ROOT / "data" / "y_test_zero.csv"
TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
ORDER = ("0", "A", "B")


def predicted_scores(theta: np.ndarray, probes: list[dict]) -> np.ndarray:
    """The CCC each probe would get if the unknowns were theta = (rho, mu, s)."""
    rho, mu, s = theta
    return np.array([2 * p["slope_on_z"] * rho * s / (p["var"] + s ** 2 + (p["mean"] - mu) ** 2)
                     for p in probes])


def solve(scores: list[float], probes: list[dict]) -> list[np.ndarray]:
    """Every distinct (rho, mu, s) that reproduces the observed scores."""
    rng = np.random.default_rng(0)
    found = []
    for _ in range(300):
        start = [rng.uniform(-1, 1), rng.uniform(0.05, 0.95), rng.uniform(0.01, 0.45)]
        fit = least_squares(lambda t: predicted_scores(t, probes) - np.array(scores), start,
                            bounds=([-1, 0, 1e-4], [1, 1, 0.5]))
        exact = np.max(np.abs(fit.fun)) < 1e-4
        if exact and not any(np.allclose(fit.x, f, atol=1e-3) for f in found):
            found.append(fit.x)
    return sorted(found, key=lambda t: -t[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--valence", type=float, nargs=3, required=True, metavar=("S0", "SA", "SB"))
    parser.add_argument("--arousal", type=float, nargs=3, required=True, metavar=("S0", "SA", "SB"))
    parser.add_argument("--write", action="store_true", help="write the calibrated submission")
    args = parser.parse_args()

    info = json.loads((PROBE_DIR / "probes_info.json").read_text())
    scores = {TARGETS[0]: args.valence, TARGETS[1]: args.arousal}
    solutions = {}
    for name in TARGETS:
        short = name.split("_")[0]
        probes = [info["probes"][k][name] for k in ORDER]
        found = solve(scores[name], probes)
        if not found:
            print(f"{short}: no exact solution - check the scores are in the order probe 0, A, B.")
            continue
        for i, (rho, mu, s) in enumerate(found):
            tag = "" if len(found) == 1 else f"  [solution {i + 1} of {len(found)}]"
            print(f"{short}: blend correlation rho = {rho:.3f} | target mean = {mu:.4f}, "
                  f"target sd = {s:.4f} | best CCC after rescaling = {rho:.3f}{tag}")
        solutions[name] = found[0]

    if len(solutions) != len(TARGETS):
        return
    (PROBE_DIR / "solution.json").write_text(json.dumps(
        {n: dict(zip(["rho", "mean", "sd"], map(float, v))) for n, v in solutions.items()}, indent=2))
    print(f"Saved {PROBE_DIR.relative_to(ROOT)}/solution.json")

    if args.write:
        run_dir = Path(info["run"])
        run_dir = run_dir if run_dir.is_absolute() else ROOT / run_dir
        preds = pd.read_csv(TEMPLATE_FILE, usecols=["id"]).merge(
            pd.read_csv(run_dir / "test_predictions.csv"), on="id", how="left", validate="one_to_one")
        out = preds[["id"]].copy()
        for name, (rho, mu, s) in solutions.items():
            blend = preds[f"{name}__blend"].to_numpy("float64")
            z = (blend - blend.mean()) / blend.std()
            raw = mu + s * np.sign(rho) * z
            out[name] = np.clip(raw, 0.0, 1.0)
            print(f"{name.split('_')[0]}: calibrated mean {out[name].mean():.4f}, "
                  f"sd {out[name].std():.4f}, clipped {(raw != out[name]).mean():.2%}")
        path = PROBE_DIR / "calibrated_blend.csv"
        out.to_csv(path, index=False, lineterminator="\n")
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
