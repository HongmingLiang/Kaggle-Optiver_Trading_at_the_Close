# Kaggle Optiver - Trading at the Close

Predict the last 10 minutes of the Nasdaq closing auction; scored by MAE. This repo holds the
EDA, the feature layer and the Kaggle kernels.

Dependencies are pinned to the sandbox image (Python 3.10 / numpy 1.26.4 / pandas 2.2.3 /
polars 1.15.0 / pyarrow 18.1.0); see `AGENTS.md` for the image digest and submission details.

```bash
uv sync
uv run python -m kaggle_optiver_trading_at_the_close.data   # train.csv -> data/cache/*.parquet
```

## Layout

```
data/                 competition data + parquet cache (gitignored)
docs/                 competition notes, EDA findings, archived writeups
kernels/env_probe/    sandbox capability and cost probe kernel
notebooks/            EDA.ipynb, factor_eval.ipynb
src/kaggle_optiver_trading_at_the_close/
  data.py             DATA: one caching entry point for train / example test files
  features/           11 feature families (basic row-wise + extended from writeups), IC helper
```
