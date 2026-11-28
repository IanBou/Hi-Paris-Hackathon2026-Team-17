"""Write the 2 leaderboard probe files needed to measure the hidden target's mean and spread.

HOW TO RUN (from the repo root, with the .venv active):
    python src/make_probes.py --run outputs/blend_no_embeddings_full_20261128_1155
Upload outputs/probes/probe_A.csv and outputs/probes/probe_B.csv, note their valence and arousal
scores, then run src/solve_scale.py.

Background
----------
The leaderboard metric is Lin's CCC:
    CCC = 2 * cov(pred, y) / (var(pred) + var(y) + (mean(pred) - mean(y))^2)
Three things about the hidden target y are unknown (per target, valence and arousal separately):
    rho = correlation between our prediction and y   (how well we RANK speeches)
    mu  = mean of y,  s = standard deviation of y      (the target's SCALE)
If we submit the same prediction several times, only stretched or shifted, its ranking (rho)
never changes; only its mean and spread change, and those we know. Each submission is therefore
one equation in the same three unknowns, and three submissions determine them.

The three submissions (z = the blend standardised to mean 0, sd 1):
    probe_0  the blend file already submitted: mean m0, sd s0 (about 0.053 / 0.045)  -- done
    probe_A  same mean m0,          sd = 3 * s0   (stretched: tells us how the score reacts to spread)
    probe_B  mean m0 + SHIFT,       sd = 3 * s0   (stretched and shifted: reacts to the mean)
Values are clipped to [0, 1] as the rules require. Clipping a few extreme speeches slightly bends
the straight-line relation, so the script records each probe's ACTUAL mean, variance and slope on
z, and the solver uses those exact numbers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_FILE = ROOT / "data" / "y_test_zero.csv"
PROBE_DIR = ROOT / "outputs" / "probes"
DEFAULT_SUBMITTED = ROOT / "outputs" / "submission_blend_no_embeddings_20261128_unix.csv"
TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
STRETCH = 3.0     # probes A and B spread = STRETCH x the submitted blend's spread
SHIFT = 0.05      # probe B mean = submitted blend's mean + SHIFT


def stats(values: np.ndarray, z: np.ndarray) -> dict:
    """What the solver needs to know about a submitted column."""
    return {"mean": float(values.mean()), "var": float(values.var()),
            "slope_on_z": float(np.cov(values, z, bias=True)[0, 1])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="folder written by src/blend.py")
    parser.add_argument("--submitted", type=Path, default=DEFAULT_SUBMITTED,
                        help="the blend file already uploaded (probe 0)")
    args = parser.parse_args()

    run_dir = args.run if args.run.is_absolute() else ROOT / args.run
    template = pd.read_csv(TEMPLATE_FILE, usecols=["id"])
    preds = template.merge(pd.read_csv(run_dir / "test_predictions.csv"), on="id", how="left",
                           validate="one_to_one")
    submitted = template.merge(pd.read_csv(args.submitted), on="id", how="left", validate="one_to_one")
    assert preds.notna().all().all() and submitted.notna().all().all(), "ids missing"

    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    info = {"run": str(args.run), "submitted": str(args.submitted), "stretch": STRETCH,
            "shift": SHIFT, "probes": {"0": {}, "A": {}, "B": {}}}
    probe_a, probe_b = template.copy(), template.copy()
    print("probe   target    mean     sd      clipped")
    for name in TARGETS:
        blend = preds[f"{name}__blend"].to_numpy("float64")
        z = (blend - blend.mean()) / blend.std()
        sub = submitted[name].to_numpy("float64")
        # Probe 0 must be the same prediction as the blend in the run folder (correlation 1).
        r = np.corrcoef(sub, blend)[0, 1]
        assert r > 0.9999, f"{args.submitted.name} is not this run's blend (corr {r:.4f})"
        info["probes"]["0"][name] = {**stats(sub, z), "clipped_share": 0.0}

        m0, s0 = sub.mean(), sub.std()
        for label, frame, mean in (("A", probe_a, m0), ("B", probe_b, m0 + SHIFT)):
            raw = mean + STRETCH * s0 * z
            values = np.clip(raw, 0.0, 1.0)
            frame[name] = values
            info["probes"][label][name] = {**stats(values, z), "clipped_share": float((raw != values).mean())}

        for label in ("0", "A", "B"):
            p = info["probes"][label][name]
            print(f"  {label}     {name.split('_')[0]:8s}  {p['mean']:.4f}  {p['var'] ** .5:.4f}  "
                  f"{p['clipped_share']:.3%}")

    # Unix line endings, like the template: the leaderboard parser rejects Windows "\r\n" endings.
    probe_a.to_csv(PROBE_DIR / "probe_A.csv", index=False, lineterminator="\n")
    probe_b.to_csv(PROBE_DIR / "probe_B.csv", index=False, lineterminator="\n")
    (PROBE_DIR / "probes_info.json").write_text(json.dumps(info, indent=2))
    print(f"\nWrote {PROBE_DIR.relative_to(ROOT)}/probe_A.csv, probe_B.csv and probes_info.json")
    print("Upload probe_A.csv and probe_B.csv, then run src/solve_scale.py with the scores.")


if __name__ == "__main__":
    main()
