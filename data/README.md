# Data (not committed)

Download from the **Hi!ckathon #7** activity on HFactory and put these files here:

```
data/x_train_final.csv     training speeches (features, no labels)
data/x_test_final.csv      test speeches (372,812 rows)
data/y_test_zero.csv       submission template: id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean
data/sample_x_test.csv     10k-row sample
```

The NRC VAD lexicon (v1) is only needed for word-level text scoring. Download it from
https://saifmohammad.com/WebPages/nrc-vad.html (free for research; accept the terms there) and
unzip it to `data/NRC-VAD-Lexicon/`. Do not commit it: its licence does not allow redistribution.

Everything in `data/` except this README is ignored by Git.
