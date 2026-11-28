"""Kaggle sandbox environment probe.

One run answers four questions:

1. Interpreter ABI (the .so is built for cpython-310; a newer image cannot import it)
2. The actual pandas / numpy versions (which decides what the local env should pin)
3. Whether the optiver2023 client imports and whether iter_test() runs to completion
4. The real API's dtype contract (is reference_price float32, is time_id exported)

A submission.csv is produced whenever possible so that the submit action itself yields a result.
"""

import glob
import os
import platform
import sys
import traceback

MARKERS = ("public_timeseries_testing_util.py", "optiver2023", "train.csv")


def log(*args):
    print(*args, flush=True)


def find_competition_dir():
    """Locate the competition data directory under /kaggle/input, up to 4 levels deep."""
    for depth in range(1, 5):
        pattern = os.path.join("/kaggle/input", *(["*"] * depth))
        for cand in sorted(glob.glob(pattern)):
            if not os.path.isdir(cand):
                continue
            if any(os.path.exists(os.path.join(cand, m)) for m in MARKERS):
                return cand
    return None


log("=" * 72)
log("BANNER  python:", sys.version.replace("\n", " "))
log("BANNER  abi tag:", sys.implementation.cache_tag, "  (the .so must match this tag)")
log("BANNER  platform:", platform.platform())
for name in ("pandas", "numpy", "pyarrow", "lightgbm", "sklearn", "polars"):
    try:
        mod = __import__(name)
        log(f"BANNER  {name:<8} {getattr(mod, '__version__', '?')}")
    except Exception as exc:  # noqa: BLE001
        log(f"BANNER  {name:<8} MISSING ({type(exc).__name__})")
log("BANNER  IS_COMPETITION_RERUN:", os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))
log("BANNER  KERNEL_RUN_TYPE:", os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
log("=" * 72)

log("/kaggle/input tree (2 levels):")
for p in sorted(glob.glob("/kaggle/input/*") + glob.glob("/kaggle/input/*/*")):
    log("   ", p)

DATA = find_competition_dir()
if DATA is None:
    log("FAIL: competition data directory not found")
    raise SystemExit(1)
log("DATA =", DATA)
log("DATA contents:", sorted(os.listdir(DATA)))

sos = sorted(glob.glob(os.path.join(DATA, "**", "*.so"), recursive=True))
log("found .so files:", sos)
log(
    "found .pyd/.whl files:",
    sorted(glob.glob(os.path.join(DATA, "**", "*.pyd"), recursive=True))
    + sorted(glob.glob(os.path.join(DATA, "**", "*.whl"), recursive=True)),
)

sys.path.insert(0, os.path.join(DATA, "optiver2023"))
sys.path.insert(0, DATA)

api_ok = False
try:
    import optiver2023  # noqa: E402

    log("import optiver2023 -> OK:", optiver2023.__file__)
    env = optiver2023.make_env()
    n = 0
    for test, rev, sub in env.iter_test():
        if n < 3:
            log(
                f"iter{n}: test {test.shape} | revealed {rev.shape} | sub {sub.shape}"
                f" | exports time_id={'time_id' in test.columns}"
            )
            if "reference_price" in test.columns:
                log("   test dtypes:", dict(test.dtypes.astype(str)))
            log("   revealed dtypes:", dict(rev.dtypes.astype(str)))
            if "currently_scored" in test.columns:
                log("   currently_scored:", test["currently_scored"].value_counts().to_dict())
        sub["target"] = 0.0
        env.predict(sub)
        n += 1
        if n % 100 == 0:
            log("   ...", n, "iterations")
    log(f"API OK: {n} iterations, submission.csv exists={os.path.exists('submission.csv')}")
    api_ok = True
except Exception:  # noqa: BLE001
    log("API FAILED:\n" + traceback.format_exc())

if not os.path.exists("submission.csv"):
    # Degraded path: if the API is unusable, fall back to the example sample_submission so the
    # submission has a result. A row-count mismatch against the hidden test set will be rejected,
    # but that rejection is itself the diagnosis.
    try:
        import pandas as pd

        fallback = pd.read_csv(os.path.join(DATA, "example_test_files", "sample_submission.csv"))
        fallback["target"] = 0.0
        fallback.to_csv("submission.csv", index=False)
        log("fallback submission written:", fallback.shape)
    except Exception:  # noqa: BLE001
        log("fallback failed:\n" + traceback.format_exc())

if os.path.exists("submission.csv"):
    import pandas as pd

    sub_df = pd.read_csv("submission.csv")
    log("FINAL submission.csv:", sub_df.shape, list(sub_df.columns))
log("PROBE_RESULT api_ok=%s data=%s" % (api_ok, DATA))