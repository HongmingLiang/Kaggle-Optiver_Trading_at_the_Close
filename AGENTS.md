# AGENTS.md

Kernel-only submissions (`is_kernels_submissions_only`), **5 per day**.

## Pin the docker image

The default image is Python 3.13, but `optiver2023/*.so` is `cpython-310`, so a plain run dies with
`ModuleNotFoundError: No module named 'optiver2023.competition'`. Pin this in `kernel-metadata.json`:

```json
"docker_image": "gcr.io/kaggle-images/python@sha256:d6c239c710c9732d8a999bd7f81f4f5ff3a4e6c9ddfb331cba95ea5c2968fc1a"
```

This digest is tag `v154` (2024-11-26), the **last** image that still ships Python 3.10 —
`v155` and later moved to Python 3.11+, which cannot import the `.so`. It gives
Python 3.10.14 / numpy 1.26.4 / pandas 2.2.3 / pyarrow 18.1.0 / polars 1.15.0 /
lightgbm 4.2.0 / xgboost 2.0.3, which is what `pyproject.toml` pins. Keep the two in sync.

The previous pin (`@sha256:e81148ce…`, tag `v136`, 2023-08-29) also runs Python 3.10 and
works, but ships polars 0.18.15 and xgboost 1.7.6 — on that image `device=` is silently
ignored. Measured versions, timings and API details: `docs/sandbox-environment.md`.

Compute on every run (verified on both images): 4 cores, 30 GB cgroup memory limit,
19.5 GB of `/kaggle/working`, **no GPU** — `enable_gpu` stays `false`, so GBDT only.

## API facts

- Data is at `/kaggle/input/competitions/optiver-trading-at-the-close` (extra `competitions/`
  level); no internet access.
- `make_env()` once per process, `iter_test()` once, exactly one `predict()` per round.
- `test` has no `time_id` and its price columns are `float32`; at a day boundary
  `revealed_targets` holds the previous day's 11,000 rows.

## Submitting

```bash
kaggle kernels push -p kernels/env_probe                        # -> version N
kaggle competitions submit optiver-trading-at-the-close \
    -k <user>/<kernel> -v N -f submission.csv -m "..."
kaggle competitions submissions -c optiver-trading-at-the-close  # submit prints nothing on success
```

All-zero baseline: private MAE **5.6036**.