"""Step 1: build y labels for the training set from the NRC lexicon features.

Label definition:
    valence = nrc_V_mean   (mean NRC valence of the lexicon-matched words in the speech, 0-1)
    arousal = nrc_A_mean   (mean NRC arousal of the lexicon-matched words in the speech, 0-1)

Output: data/y_train_nrc.csv with columns
    id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean
one row per speech, in the same order as data/x_train_final.csv, and with the same column
names as the submission template (data/y_test_zero.csv).

Note: speeches where no word matched the lexicon carry a placeholder of 0.5 in nrc_V_mean and
nrc_A_mean. They are kept (so the file lines up row for row with the train file); the script
reports how many there are.

Usage (from the repo root):
    python src/make_labels.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = ROOT / "data" / "x_train_final.csv"
OUT_FILE = ROOT / "data" / "y_train_nrc.csv"

COLUMNS = {
    "id": "id",
    "nrc_V_mean": "valence_chunks_weighted_mean",
    "nrc_A_mean": "arousal_chunks_weighted_mean",
}


def main() -> None:
    # Read only the 4 columns we need from the ~2 GB file (fast and light on memory).
    df = pd.read_csv(TRAIN_FILE, usecols=[*COLUMNS, "nrc_hit_count_log"])
    df = df[[*COLUMNS, "nrc_hit_count_log"]]          # usecols does not keep file order of names

    # Checks before writing anything.
    assert df["id"].is_unique, "duplicate ids in the train file"
    missing = df[list(COLUMNS)[1:]].isna().sum()
    assert missing.sum() == 0, f"missing lexicon values:\n{missing}"
    no_match = np.expm1(df["nrc_hit_count_log"]).round() == 0

    labels = df[list(COLUMNS)].rename(columns=COLUMNS)
    labels.to_csv(OUT_FILE, index=False, lineterminator="\n")

    print(f"Wrote {len(labels):,} rows to {OUT_FILE.relative_to(ROOT)}")
    print(f"Speeches with no lexicon match (label = 0.5 placeholder): {no_match.sum():,} "
          f"({no_match.mean():.1%})")
    print(labels.drop(columns="id").describe().round(3).to_string())


if __name__ == "__main__":
    main()
