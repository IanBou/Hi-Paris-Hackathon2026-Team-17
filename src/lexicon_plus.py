"""Component N: the effect of negation on the lexicon score, built from the provided columns.

HOW TO RUN (from the repo root, .venv active), after distill.py wrote components_test.csv:
    python src/lexicon_plus.py
Writes outputs/probes/comp_N_test.csv (calibrated, to upload once and measure N's score) and adds
valence_N / arousal_N to outputs/probes/components_test.csv for stack.py.
The full final model runs in one command with src/run_pipeline.py, which uses negation_scores().

Why
---
The lexicon mean l_i (nrc_V_mean / nrc_A_mean) treats "not good" as "good". The NRC features were
computed by the organisers on an English version of each speech, which we do not have, so we cannot
re-score words ourselves; but two provided columns describe exactly the words we need:
    f = ctx_negation_scope_hit_fraction : share of the matched words that sit in the 4 tokens after
                                          a negation ("not", "never", ...)
    m = ctx_negation_scope_valence_mean : mean score of those negated words (0.5 if there are none)
                                          (ctx_negation_scope_arousal_mean for arousal)
If every negated word were read in reverse (v -> 1 - v), the speech's mean would change by exactly
    N = f * (1 - 2m)
(the negated words contribute f*n*m to the sum before the flip and f*n*(1-m) after; divide by n).
N is 0 when nothing is negated. We do not choose how strongly negation flips a word: the stacking
weight of N decides it. Like R, N is taken relative to the speech's parliament-year (minus the shrunk
group mean), set to 0 for speeches with no matched word, and standardised.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from components import (HITS, PROBE_DIR, ROOT, TARGETS, TEMPLATE_FILE, TEST_FILE, shrunk_group_mean,
                        standardise, write_submission)

F_COL = "ctx_negation_scope_hit_fraction"
M_COL = {"valence_chunks_weighted_mean": "ctx_negation_scope_valence_mean",
         "arousal_chunks_weighted_mean": "ctx_negation_scope_arousal_mean"}
NEEDED = ["id", "date", "source", HITS, F_COL, *M_COL.values()]


def negation_scores(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """{target column: standardised N} for the speeches in df (needs the NEEDED columns)."""
    source = df["source"].astype(str).to_numpy()
    year = pd.to_datetime(df["date"], errors="coerce").dt.year.fillna(-1).astype(int).to_numpy()
    has = np.expm1(df[HITS].to_numpy("float64")).round() >= 1
    f = np.nan_to_num(df[F_COL].to_numpy("float64"), nan=0.0)
    out = {}
    for name, m_col in M_COL.items():
        m = np.nan_to_num(df[m_col].to_numpy("float64"), nan=0.5)
        raw = f * (1 - 2 * m)
        group = shrunk_group_mean(raw, has.astype(float), source, year)
        out[name] = standardise(np.where(has, raw - group, 0.0))
    return out


def main() -> None:
    template = pd.read_csv(TEMPLATE_FILE)
    solution = json.loads((PROBE_DIR / "solution.json").read_text())
    table_file = PROBE_DIR / "components_test.csv"
    table = pd.read_csv(table_file)
    assert (table["id"].values == template["id"].values).all(), "components_test.csv id order differs"

    feats = pd.read_csv(TEST_FILE, usecols=NEEDED, low_memory=False)
    df = template[["id"]].merge(feats, on="id", how="left", validate="one_to_one")
    N = negation_scores(df)
    f = np.nan_to_num(df[F_COL].to_numpy("float64"), nan=0.0)
    print(f"Speeches with negated lexicon words: {(f > 0).mean():.1%}")
    for name, (short, _) in TARGETS.items():
        table[f"{short}_N"] = N[name]
        others = [c for c in ("R", "B", "S", "D") if f"{short}_{c}" in table.columns]
        corr = ", ".join(f"{c} {np.corrcoef(N[name], table[f'{short}_{c}'])[0, 1]:+.2f}" for c in others)
        print(f"{short}: corr(N, ...) {corr}")

    table.to_csv(table_file, index=False)
    path = PROBE_DIR / "comp_N_test.csv"
    write_submission(path, template, N, solution)
    print(f"Updated {table_file.relative_to(ROOT)}; wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
