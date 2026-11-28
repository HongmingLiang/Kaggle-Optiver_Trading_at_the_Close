# AGENTS.md

Kernel-only submissions (`is_kernels_submissions_only`), **5 per day**.

## Pin the docker image

The default image is Python 3.13, but `optiver2023/*.so` is `cpython-310`, so a plain run dies with
`ModuleNotFoundError: No module named 'optiver2023.competition'`. Pin this in `kernel-metadata.json`:

```json
"docker_image": "gcr.io/kaggle-images/python@sha256:e81148ce8405a2047cf7db685a7f46009dfb9e5f4d417458d75b7ea6d4d37671"
```

The sandbox then becomes Python 3.10.12 / pandas 2.0.3 / numpy 1.23.5, which is what
`pyproject.toml` pins. Keep the two in sync.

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