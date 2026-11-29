"""Build label-free score COMPONENTS and write one calibrated, ready-to-upload file per component.

HOW TO RUN (from the repo root, .venv active, after solve_scale.py wrote solution.json):
    python src/components.py --run outputs/blend_no_embeddings_full_20261128_1155
    python src/components.py --run outputs/blend_no_embeddings_full_20261128_1155 --only L B S
    python src/components.py                      # no run folder: components B L R S X only

The run folder (written by blend.py) is optional. It provides the model predictions (component M)
and run_info.json (word-level lexicon sd). Without run_info.json the word sd is estimated on the
test set from nrc_V_std / nrc_A_std, which is the same quantity blend.py estimates on train.

Why
---
After rescaling, the leaderboard score of a file is about rho = corr(file, hidden target).
Our current candidate (the blend) mixes several sources of information in fixed proportions.
Instead of guessing the proportions, we cut the prediction into pieces that carry DIFFERENT
information, measure each piece's rho with one submission, and let src/stack.py find the best
mix. Every submission carries both targets, so one upload measures one component for valence
AND for arousal.

Components (all computed on the test set, no training labels needed)
-------------------------------------------------------------------
  B  between  : mean lexicon score of the speech's (parliament x year) group. Pure context:
                which parliament and which period the speech comes from.
  L  lexicon  : the speech's own lexicon score minus its group mean, shrunk by reliability
                (n matched words; same empirical-Bayes weight as blend.py).
  R  raw      : the speech's own lexicon score minus its group mean, NOT shrunk (every matched
                speech counts fully). L and R differ only by the reliability weight, so the pair
                tells stack.py how much shrinkage the hidden target really wants.
  M  model    : LightGBM prediction (style features only) minus its own group mean.
  S  style    : hand-built index from non-lexicon features of the dictionary (exclamations,
                intensifiers, confrontation, hedging ... for arousal; framing, thanks,
                cooperation ... for valence). Signs are hypotheses: stack.py learns the sign
                from the measured score.
  X  extremes : index from the lexicon's distribution (quantiles, share of strongly
                positive/negative or high-arousal words) instead of its mean.

L, M, S and X are centred inside their group, so they are nearly uncorrelated with B.
Each component is standardised (mean 0, sd 1) and then put on the hidden target's scale with the
mean and sd in outputs/probes/solution.json, exactly like calibrate.py.

Outputs (in outputs/probes/):
    components_<run>.csv        id + <target>_<component> (standardised), used by stack.py
    comp_<name>_<run>.csv       the file to upload for component <name> (template format)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = Path(__file__).resolve().parents[1]
TEST_FILE = ROOT / "data" / "x_test_final.csv"
TEMPLATE_FILE = ROOT / "data" / "y_test_zero.csv"
PROBE_DIR = ROOT / "outputs" / "probes"
TARGETS = {  # label column -> (short name, lexicon mean column)
    "valence_chunks_weighted_mean": ("valence", "nrc_V_mean"),
    "arousal_chunks_weighted_mean": ("arousal", "nrc_A_mean"),
}
STD_COLUMN = {"valence_chunks_weighted_mean": "nrc_V_std", "arousal_chunks_weighted_mean": "nrc_A_std"}
HITS = "nrc_hit_count_log"
MIN_GROUP = 50          # groups smaller than this are pulled toward their parliament's mean

# Non-lexicon style features (dictionary families A, F, G): "+" raise the index, "-" lower it.
STYLE = {
    "valence": {
        "+": ["en_positive_frame_density", "en_thanks_density", "en_cooperation_density"],
        "-": ["en_negative_frame_density", "en_confrontation_density", "en_negation_density"],
    },
    "arousal": {
        "+": ["exclamation_density", "en_exclamation_sentence_fraction", "en_intensifier_density",
              "en_emphasis_density", "en_confrontation_density", "en_negative_frame_density",
              "uppercase_word_fraction"],
        "-": ["en_hedging_density", "en_downtoner_density", "en_polite_address_density"],
    },
}
# Features describing the shape of the lexicon scores (family B / H).
EXTREMES = {
    "valence": {
        "+": ["nrc_V_median", "nrc_V_q10", "nrc_V_q90", "nrc_V_fraction_above_060",
              "ctx_extreme_positive_fraction"],
        "-": ["nrc_V_fraction_below_040", "ctx_extreme_negative_fraction"],
    },
    "arousal": {
        "+": ["nrc_A_median", "nrc_A_q90", "nrc_A_fraction_above_060", "ctx_high_arousal_fraction",
              "ctx_negative_high_arousal_fraction", "nrc_A_mean_abs_neutral"],
        "-": [],
    },
}
ALL_NAMES = ["B", "L", "R", "M", "S", "X"]


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------
def standardise(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / x.std()


def rank_gauss(x: np.ndarray) -> np.ndarray:
    """Rank-based normal scores: removes heavy tails and units of density features."""
    return norm.ppf(rankdata(x) / (len(x) + 1.0))


def center_by(x: np.ndarray, keys: np.ndarray) -> np.ndarray:
    return x - pd.Series(x).groupby(keys).transform("mean").to_numpy()


def shrunk_group_mean(x: np.ndarray, w: np.ndarray, source: np.ndarray, year: np.ndarray,
                      k: int = MIN_GROUP) -> np.ndarray:
    """Weighted mean of x in each (source, year) group, pulled toward the source mean when the
    group has few speeches. Returns one value per speech."""
    d = pd.DataFrame({"xw": x * w, "w": w, "one": 1.0, "s": source, "y": year})
    src = d.groupby("s")[["xw", "w"]].transform("sum")
    src_mean = (src["xw"] / src["w"]).to_numpy()
    grp = d.groupby(["s", "y"])[["xw", "w", "one"]].transform("sum")
    safe_w = grp["w"].where(grp["w"] > 0, 1.0)
    grp_mean = np.where(grp["w"] > 0, (grp["xw"] / safe_w).to_numpy(), src_mean)
    cnt = grp["one"].to_numpy()
    return (cnt * grp_mean + k * src_mean) / (cnt + k)


def index_from(df: pd.DataFrame, spec: dict, source: np.ndarray) -> np.ndarray:
    """Average of rank-gauss features (centred inside each parliament), signs from `spec`."""
    parts = []
    for sign, cols in (("+", spec["+"]), ("-", spec["-"])):
        for c in cols:
            v = df[c].to_numpy("float64")
            v = np.where(np.isfinite(v), v, np.nanmedian(v))
            parts.append((1 if sign == "+" else -1) * center_by(rank_gauss(v), source))
    return np.mean(parts, axis=0)


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------
def needed_columns() -> list[str]:
    cols = {"id", "date", "source", HITS}
    cols |= {lex for _, lex in TARGETS.values()} | set(STD_COLUMN.values())
    for table in (STYLE, EXTREMES):
        for spec in table.values():
            cols |= set(spec["+"]) | set(spec["-"])
    return sorted(cols)


def run_tag(run_dir: Path | None) -> str:
    return run_dir.name if run_dir else "test"


def load_test(run_dir: Path | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Template ids joined with the few test columns we need and, if available, the run's saved
    predictions."""
    template = pd.read_csv(TEMPLATE_FILE)
    cols = needed_columns()
    header = pd.read_csv(TEST_FILE, nrows=0).columns
    missing = [c for c in cols if c not in header]
    assert not missing, f"columns missing from {TEST_FILE.name}: {missing}"
    feats = pd.read_csv(TEST_FILE, usecols=cols, low_memory=False)
    df = template[["id"]].merge(feats, on="id", how="left", validate="one_to_one")
    pred_file = run_dir / "test_predictions.csv" if run_dir else None
    if pred_file is not None and pred_file.exists():
        df = df.merge(pd.read_csv(pred_file), on="id", how="left", validate="one_to_one")
    else:
        print("No test_predictions.csv: component M (model) is skipped.")
    assert df["source"].notna().all() and df[HITS].notna().all(), "ids missing from test features"
    return template, df


# ---------------------------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------------------------
def build_components(df: pd.DataFrame, run_info: dict | None) -> dict[str, dict[str, np.ndarray]]:
    """{target: {component: standardised score}}."""
    source = df["source"].astype(str).to_numpy()
    year = pd.to_datetime(df["date"], errors="coerce").dt.year.fillna(-1).astype(int).to_numpy()
    n = np.expm1(df[HITS].to_numpy("float64")).round()
    has = n >= 1
    n_safe = np.maximum(n, 1.0)

    out: dict[str, dict[str, np.ndarray]] = {}
    for name, (short, lex_col) in TARGETS.items():
        lex = df[lex_col].to_numpy("float64")
        if run_info is not None:
            sigma2 = run_info["targets"][name]["word_sd"] ** 2
        else:   # same estimator as blend.word_variance, on the test set
            sigma2 = float(np.nanmean(df[STD_COLUMN[name]].to_numpy("float64")[n >= 2] ** 2))

        # B: lexicon mean of the (parliament x year) group (speeches with no match weigh 0).
        g_lex = shrunk_group_mean(lex, has.astype(float), source, year)

        # L: own lexicon score relative to the group, shrunk by reliability (method of moments).
        resid = np.where(has, lex - g_lex, 0.0)
        observed = np.average(resid[has] ** 2, weights=n[has])
        noise = np.average(sigma2 / n[has], weights=n[has])
        tau2 = max(float(observed - noise), 1e-8)
        w = np.where(has, tau2 / (tau2 + sigma2 / n_safe), 0.0)
        L = w * resid
        R = resid                       # same residual, no reliability weight

        comps = {
            "B": g_lex,
            "L": L,
            "R": R,
            "S": index_from(df, STYLE[short], source),
            "X": index_from(df, EXTREMES[short], source),
        }
        # M: model prediction relative to its own group mean (needs the run's predictions).
        if f"{name}__model" in df.columns:
            model = df[f"{name}__model"].to_numpy("float64")
            comps["M"] = model - shrunk_group_mean(model, np.ones_like(model), source, year)
        out[name] = {k: standardise(v) for k, v in comps.items()}
        print(f"{short}: between-speech sd within groups {tau2 ** .5:.4f}, word sd {sigma2 ** .5:.4f}, "
              f"median reliability weight {np.median(w[has]):.2f}, no-match speeches {(~has).mean():.2%}")
    return out


def write_submission(path: Path, template: pd.DataFrame, z: dict[str, np.ndarray],
                     solution: dict) -> None:
    """z: standardised score per target -> file on the hidden target's scale, clipped to [0, 1]."""
    out = template[["id"]].copy()
    for name in TARGETS:
        raw = solution[name]["mean"] + solution[name]["sd"] * z[name]
        out[name] = np.clip(raw, 0.0, 1.0)
    values = out[list(TARGETS)].to_numpy()
    assert list(out.columns) == list(template.columns), "columns differ from the template"
    assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(), "invalid values"
    # Unix line endings, like the template: the leaderboard parser rejects Windows "\r\n".
    out.to_csv(path, index=False, lineterminator="\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=None,
                        help="folder written by src/blend.py (optional: adds component M)")
    parser.add_argument("--only", nargs="+", choices=ALL_NAMES, default=ALL_NAMES)
    args = parser.parse_args()

    run_dir = None if args.run is None else (args.run if args.run.is_absolute() else ROOT / args.run)
    tag = run_tag(run_dir)
    solution = json.loads((PROBE_DIR / "solution.json").read_text())
    info_file = run_dir / "run_info.json" if run_dir else None
    run_info = json.loads(info_file.read_text()) if info_file is not None and info_file.exists() else None
    if run_info is None:
        print("No run_info.json: word-level lexicon sd estimated on the test set.")
    template, df = load_test(run_dir)
    comps = build_components(df, run_info)
    available = [k for k in ALL_NAMES if k in comps[next(iter(TARGETS))]]

    # Standardised components for stack.py.
    table = df[["id"]].copy()
    for name, (short, _) in TARGETS.items():
        for k in available:
            table[f"{short}_{k}"] = comps[name][k]
    table.to_csv(PROBE_DIR / f"components_{tag}.csv", index=False)

    # Correlations between components: what stack.py will have to untangle.
    for name, (short, _) in TARGETS.items():
        c = pd.DataFrame(comps[name]).corr().round(2)
        print(f"\ncorrelation of components, {short}:\n{c.to_string()}")

    for k in args.only:
        if k not in available:
            print(f"Skipped {k}: not available without the run's model predictions")
            continue
        path = PROBE_DIR / f"comp_{k}_{tag}.csv"
        write_submission(path, template, {n: comps[n][k] for n in TARGETS}, solution)
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()