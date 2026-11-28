# Kaggle Optiver - Trading at the Close

Kaggle competition *Optiver - Trading at the Close*

Dependencies are pinned to the Kaggle sandbox (Python 3.10 / pandas 2.0.3 / numpy 1.23.5);
see `AGENTS.md` for submission details.

```bash
uv sync
uv run python scripts/make_cache.py   # train.csv -> data/cache/*.parquet
```

- `data/` — competition data and parquet cache (gitignored)
- `kernels/` — submission kernels
- `docs/` — competition notes
