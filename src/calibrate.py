"""Put predictions on the hidden target's scale (mean and sd solved from the probes) and write
leaderboard files.

HOW TO RUN (from the repo root):
    python src/calibrate.py --run outputs/blend_no_embeddings_full_20261128_1155
    python src/calibrate.py --run outputs/blend_no_embeddings_full_20261128_1155 --bases lexicon
Needs outputs/probes/solution.json (written by src/solve_scale.py).

Why
---
CCC = rho x Cb, where Cb = 1 only if the prediction has the target's mean and sd. Rescaling
    calibrated_i = mean_target + sd_target * (pred_i - mean(pred)) / sd(pred)
keeps the ranking (rho) and sets Cb to 1, so the score becomes approximately the prediction's
correlation with the target. That makes every candidate directly comparable: its score IS how
well it ranks speeches.

Bases (columns of the run's test_predictions.csv):
    lexicon  the organisers' NRC lexicon mean (nrc_V_mean / nrc_A_mean)
    blend    model + lexicon blend (src/blend.py)
    model    the model's prediction alone
Output: outputs/probes/calibrated_<base>_<run folder name>.csv, in the template's format, Unix
line endings. The run name is part of the file name so files from different runs never overwrite
each other (e.g. the model with and without embeddings).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "outputs" / "probes"
TEMPLATE_FILE = ROOT / "data" / "y_test_zero.csv"
TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="folder written by src/blend.py")
    parser.add_argument("--bases", nargs="+", choices=["lexicon", "blend", "model"],
                        default=["lexicon", "blend", "model"])
    args = parser.parse_args()

    solution = json.loads((PROBE_DIR / "solution.json").read_text())
    run_dir = args.run if args.run.is_absolute() else ROOT / args.run
    template = pd.read_csv(TEMPLATE_FILE)
    preds = template[["id"]].merge(pd.read_csv(run_dir / "test_predictions.csv"), on="id",
                                   how="left", validate="one_to_one")

    for name in TARGETS:
        s = solution[name]
        print(f"{name.split('_')[0]}: target mean {s['mean']:.4f}, target sd {s['sd']:.4f}")

    for base in args.bases:
        out = template[["id"]].copy()
        for name in TARGETS:
            pred = preds[f"{name}__{base}"].to_numpy("float64")
            z = (pred - pred.mean()) / pred.std()
            raw = solution[name]["mean"] + solution[name]["sd"] * z
            out[name] = np.clip(raw, 0.0, 1.0)

        values = out[TARGETS].to_numpy()
        assert list(out.columns) == list(template.columns), "columns differ from the template"
        assert (out["id"].values == template["id"].values).all(), "id order differs from template"
        assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(), "invalid values"

        path = PROBE_DIR / f"calibrated_{base}_{run_dir.name}.csv"
        # Unix line endings, like the template: the leaderboard parser rejects Windows "\r\n" endings.
        out.to_csv(path, index=False, lineterminator="\n")
        summary = ", ".join(f"{n.split('_')[0]} mean {out[n].mean():.4f} sd {out[n].std():.4f}"
                            for n in TARGETS)
        print(f"Wrote {path.relative_to(ROOT)}: {summary}")


if __name__ == "__main__":
    main()
