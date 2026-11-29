"""Kaggle sandbox environment probe for Optiver - Trading at the Close.

Design goal: one run answers every question that blocks a design decision, and the
answers are the ones the four archived writeups actually depend on (polars `over()`,
`xgboost`'s `reg:absoluteerror`, per-day `h5py` loading, numba triplet imbalance, ...).

Sections
    0  runtime identity      ABI, cpu/memory/disk ceilings, GPU presence
    1  package inventory     versions + import paths
    2  capability matrix     the exact API/feature each writeup needs
    3  data contract         files, schema, dtypes, date range
    4  cost model            measured timings, extrapolated to a full run budget
    5  competition API       make_env() / iter_test() contract, per-round shape

Everything is guarded: a failing check is recorded and reported, it never aborts the
probe. A machine-readable `probe_report.json` is written next to submission.csv.

Set PROBE_DATA_DIR to point at the competition data when running outside the sandbox.
Set PROBE_SKIP_HEAVY=1 to skip the cost model (it reads the full train.csv).
"""

from __future__ import annotations

import gc
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from typing import Any

RESULTS: list[dict] = []
TIMINGS: dict[str, float] = {}
ROLLING: dict[str, str] = {"kwarg": "?"}  # which kwarg this polars wants for rolling_mean


def rolling_mean(expr, window: int):
    """hyd writes rolling_mean(100, min_periods=1); polars >=1.21 renamed it to min_samples."""
    for kwarg in ("min_periods", "min_samples"):
        try:
            out = expr.rolling_mean(window, **{kwarg: 1})
        except Exception:  # noqa: BLE001  (ArgumentRemovedError, TypeError, ...)
            continue
        ROLLING["kwarg"] = kwarg
        return out
    raise RuntimeError("rolling_mean accepts neither min_periods= nor min_samples=")
PANEL_WIDTH = 46


# --------------------------------------------------------------------------------------
# reporting helpers
# --------------------------------------------------------------------------------------
def log(*args) -> None:
    print(*args, flush=True)


def record(
    section: str, name: str, ok: bool | None, detail: str = "", critical: bool = False
) -> None:
    RESULTS.append(
        {
            "section": section,
            "name": name,
            "ok": ok,
            "critical": critical,
            "detail": str(detail),
        }
    )
    if ok is True:
        status = "PASS"
    elif ok is False:
        status = "FAIL!" if critical else "FAIL"
    else:
        status = "----"
    log(f"[{section:<5}] {name:<{PANEL_WIDTH}} {status:<5}  {detail}")


def _short_tb(exc: BaseException) -> str:
    lines = [ln for ln in traceback.format_exc().strip().splitlines() if ln.strip()]
    return f"{type(exc).__name__}: {exc}" if not lines else lines[-1].strip()


def check(
    section: str, name: str, fn, requires: str | None = None, critical: bool = False
) -> Any:
    """Run fn(); record a PASS with its return value, or a FAIL with the exception."""
    try:
        detail = fn()
        record(section, name, True, "" if detail is None else detail, critical)
        return detail
    except Exception as exc:  # noqa: BLE001
        if requires and isinstance(exc, ImportError):
            record(section, name, None, f"skipped: {requires} not installed", critical)
            return None
        record(section, name, False, _short_tb(exc), critical)
        return None


@contextmanager
def timed(key: str):
    t0 = time.perf_counter()
    yield
    TIMINGS[key] = time.perf_counter() - t0
    log(f"[time ] {key:<{PANEL_WIDTH}} {TIMINGS[key]:8.2f}s")


def _read_file(path: str) -> str | None:
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return None


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


# --------------------------------------------------------------------------------------
# 0. runtime identity
# --------------------------------------------------------------------------------------
def section_identity() -> None:
    log("=" * 78)
    log("0. RUNTIME IDENTITY")
    log("=" * 78)

    record("id", "python", True, sys.version.replace("\n", " "))
    record("id", "abi tag", True, f"{sys.implementation.cache_tag}  (optiver2023/*.so needs cpython-310)")
    record("id", "platform", True, platform.platform())
    record("id", "executable", True, sys.executable)

    cpus = os.cpu_count() or 0
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = cpus
    record("id", "cpu count", True, f"os.cpu_count()={cpus} affinity={affinity}")

    mem_total = _read_file("/proc/meminfo")
    if mem_total:
        kv = {}
        for line in mem_total.splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                kv[parts[0].strip()] = parts[1].strip()
        record("id", "host memory", True, f"{kv.get('MemTotal')} total / {kv.get('MemAvailable')} available")

    cgroup = _read_file("/sys/fs/cgroup/memory.max") or _read_file(
        "/sys/fs/cgroup/memory/memory.limit_in_bytes"
    )
    if cgroup:
        try:
            record("id", "cgroup memory limit", True, _human(int(cgroup)))
        except ValueError:
            record("id", "cgroup memory limit", True, cgroup)

    target = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
    try:
        du = shutil.disk_usage(target)
        record("id", "disk", True, f"{_human(du.free)} free of {_human(du.total)} at {target}")
    except OSError as exc:
        record("id", "disk", False, str(exc))

    # GPU: collect several independent signals, since "no GPU" must be a conclusion, not a guess
    facts = []
    smi = None
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        smi = None
    facts.append(f"nvidia-smi={'present' if smi else 'absent'}")
    if smi:
        facts.append(smi.replace("\n", " | "))
    driver = _read_file("/proc/driver/nvidia/version")
    facts.append("driver=" + (driver.splitlines()[0][:40] if driver else "none"))
    devs = sorted(glob.glob("/dev/nvidia*"))
    facts.append(f"/dev/nvidia*={devs or 'none'}")
    for var in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        facts.append(f"{var}={os.environ.get(var, '<unset>')}")
    has_gpu = bool(smi) or bool(devs)
    record("id", "GPU", has_gpu if has_gpu else None, "  ".join(facts))

    def _torch_cuda() -> str:
        import torch

        return f"torch {torch.__version__} cuda={torch.cuda.is_available()}"

    check("id", "torch.cuda", _torch_cuda, requires="torch")

    for var in ("KAGGLE_IS_COMPETITION_RERUN", "KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_URL_BASE"):
        record("id", var, None, os.environ.get(var, "<unset>"))


# --------------------------------------------------------------------------------------
# 1. package inventory
# --------------------------------------------------------------------------------------
PACKAGES = [
    # (name, critical?)  -- critical means "the baseline recipe cannot run without it"
    ("numpy", True),
    ("pandas", True),
    ("pyarrow", True),
    ("polars", True),
    ("lightgbm", True),
    ("xgboost", True),
    ("catboost", False),
    ("scipy", False),
    ("sklearn", False),
    ("numba", False),
    ("h5py", False),
    ("joblib", False),
    ("tqdm", False),
    ("optuna", False),
    ("psutil", False),
]


def section_packages() -> None:
    log("")
    log("=" * 78)
    log("1. PACKAGE INVENTORY  (critical = the pinned recipe needs it)")
    log("=" * 78)
    for name, critical in PACKAGES:
        try:
            mod = __import__(name)
            origin = getattr(mod, "__file__", "?")
            record("pkg", name, True, f"{getattr(mod, '__version__', '?')}  ({origin})", critical)
        except Exception as exc:  # noqa: BLE001
            record("pkg", name, False, f"MISSING ({type(exc).__name__})", critical)


# --------------------------------------------------------------------------------------
# 2. capability matrix
# --------------------------------------------------------------------------------------
def section_capabilities() -> None:
    log("")
    log("=" * 78)
    log("2. CAPABILITY MATRIX  (what the four writeups actually use)")
    log("=" * 78)

    # ---- polars: hyd (1st) and ADAM (9th) feature code is polars-only ----------------
    def polars_exprs() -> str:
        import polars as pl

        df = pl.DataFrame(
            {
                "date_id": [0, 0, 0, 0, 0, 0],
                "stock_id": [0, 0, 1, 1, 2, 2],
                "seconds_in_bucket": [0, 10, 0, 10, 0, 10],
                "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )
        out = df.with_columns(
            [
                # hyd: seconds_in_bucket_group
                pl.when(pl.col("seconds_in_bucket") < 300)
                .then(0)
                .when(pl.col("seconds_in_bucket") < 480)
                .then(1)
                .otherwise(2)
                .cast(pl.Float32)
                .alias("sib_group"),
                # hyd: group_first_ratio
                (pl.col("x").first() / pl.col("x"))
                .over(["date_id", "stock_id"])
                .cast(pl.Float32)
                .alias("first_ratio"),
                # hyd: group_expanding_mean100 -- kwarg name moved between polars versions
                (rolling_mean(pl.col("x"), 2) / pl.col("x"))
                .over(["date_id", "stock_id"])
                .cast(pl.Float32)
                .alias("roll_ratio"),
                # hyd: rank-based feature
                (
                    pl.col("x").rank(descending=True, method="ordinal") / pl.col("x").count()
                )
                .over(["date_id", "seconds_in_bucket"])
                .cast(pl.Float32)
                .alias("sib_rank"),
                # ADAM: shift(-n) then shift(+n) "target mock" trick
                pl.col("x").shift(-1).over(["stock_id", "date_id"]).alias("mock_mid"),
            ]
        )
        # the inverse shift is what removes the leakage
        out = out.with_columns(
            pl.col("mock_mid").shift(1).over(["stock_id", "date_id"]).alias("mock_back")
        )
        n = out.height
        assert n == 6, n
        assert out["mock_back"][1] is None or out["mock_back"][1] != out["mock_mid"][1]
        groupby_api = "group_by" if hasattr(pl.DataFrame, "group_by") else "groupby"
        return (
            f"{pl.__version__}  groupby api={groupby_api}  "
            f"rolling_mean kwarg={ROLLING['kwarg']}  exprs ok"
        )

    check("cap", "polars", polars_exprs, requires="polars", critical=True)

    def polars_io() -> str:
        import numpy as np
        import pandas as pd
        import polars as pl

        pdf = pd.DataFrame({"a": np.arange(10, dtype=np.float32), "b": list("abcdefghij")})
        df = pl.from_pandas(pdf)
        assert df.height == 10
        back = df.to_pandas()
        assert back.shape == (10, 2)
        return "from_pandas/to_pandas ok (null semantics differ from pandas: beware fill_null)"

    check("cap", "polars <-> pandas", polars_io, requires="polars")

    def parquet_roundtrip() -> str:
        import numpy as np
        import pandas as pd

        df = pd.DataFrame(
            {"a": np.array([1.5, 2.5], dtype=np.float32), "b": np.array([1, 2], dtype=np.int8)}
        )
        df.to_parquet("/tmp/_probe.parquet", index=False)
        back = pd.read_parquet("/tmp/_probe.parquet")
        assert str(back["a"].dtype) == "float32", back.dtypes
        return f"parquet keeps float32/float32 -> {dict(back.dtypes.astype(str))}"

    check("cap", "parquet dtype fidelity", parquet_roundtrip, requires="pandas", critical=True)

    def polars_parquet() -> str:
        import numpy as np
        import polars as pl

        df = pl.DataFrame({"a": np.arange(10, dtype=np.float32), "g": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]})
        df.write_parquet("/tmp/_probe_pl.parquet")
        lazy = pl.scan_parquet("/tmp/_probe_pl.parquet")
        # groupby on LazyFrame was renamed group_by in 0.19
        group = getattr(lazy, "group_by", None) or lazy.groupby
        n = group("g").agg(pl.col("a").mean()).collect().height
        assert n == 5, n
        return f"write_parquet + scan_parquet(...).collect() ok (lazy api={'group_by' if hasattr(lazy, 'group_by') else 'groupby'})"

    check("cap", "polars parquet scan", polars_parquet, requires="polars")

    # ---- xgboost: ADAM (9th) and 14th rely on MAE objective ---------------------------
    def xgb_version() -> str:
        import xgboost as xgb

        return xgb.__version__

    check("cap", "xgboost version", xgb_version, requires="xgboost")

    def xgb_mae_objective() -> str:
        import numpy as np
        import xgboost as xgb

        X = np.random.RandomState(0).rand(64, 4).astype(np.float32)
        y = np.random.RandomState(0).rand(64).astype(np.float32)
        model = xgb.XGBRegressor(n_estimators=4, max_depth=2, objective="reg:absoluteerror")
        model.fit(X, y)
        pred = model.predict(X)
        return f"reg:absoluteerror ok, pred[0]={pred[0]:.4f}"

    check("cap", "xgboost reg:absoluteerror", xgb_mae_objective, requires="xgboost", critical=True)

    def xgb_device_param() -> str:
        import numpy as np
        import xgboost as xgb

        major = int(str(xgb.__version__).split(".")[0])
        X = np.random.RandomState(0).rand(32, 3).astype(np.float32)
        y = np.random.RandomState(0).rand(32).astype(np.float32)
        model = xgb.XGBRegressor(n_estimators=3, max_depth=2, device="cpu", tree_method="hist")
        model.fit(X, y)
        model.predict(X)
        if major < 2:
            # xgboost logs `Parameters: { "device" } are not used.` and keeps running on CPU,
            # so a plain "it accepted the kwarg" check would be a false PASS.
            raise RuntimeError(
                f"xgboost {xgb.__version__} < 2.0 silently ignores device= "
                "(it logs: Parameters: { device } are not used) -> use tree_method='hist' only"
            )
        return f"device='cpu' honoured on xgboost {xgb.__version__}"

    check("cap", "xgboost device= param", xgb_device_param, requires="xgboost")

    def xgb_model_io() -> str:
        import numpy as np
        import xgboost as xgb

        X = np.random.RandomState(0).rand(32, 3).astype(np.float32)
        y = np.random.RandomState(0).rand(32).astype(np.float32)
        model = xgb.XGBRegressor(n_estimators=3).fit(X, y)
        path = "/tmp/_probe_xgb.json"
        model.save_model(path)
        other = xgb.XGBRegressor()
        other.load_model(path)
        assert abs(float(other.predict(X)[0]) - float(model.predict(X)[0])) < 1e-6
        return "save_model/load_model json round-trip ok"

    check("cap", "xgboost model json io", xgb_model_io, requires="xgboost")

    # ---- lightgbm --------------------------------------------------------------------
    def lgb_mae() -> str:
        import lightgbm as lgb
        import numpy as np

        X = np.random.RandomState(0).rand(64, 4).astype(np.float32)
        y = np.random.RandomState(0).rand(64).astype(np.float32)
        model = lgb.LGBMRegressor(n_estimators=4, objective="regression_l1", verbose=-1)
        model.fit(X, y)
        return f"{lgb.__version__} regression_l1 ok, pred[0]={model.predict(X)[0]:.4f}"

    check("cap", "lightgbm regression_l1", lgb_mae, requires="lightgbm", critical=True)

    # ---- catboost: hyd's 0.5-weight model --------------------------------------------
    def cat_mae() -> str:
        import catboost
        import numpy as np

        X = np.random.RandomState(0).rand(64, 4).astype(np.float32)
        y = np.random.RandomState(0).rand(64).astype(np.float32)
        model = catboost.CatBoostRegressor(
            iterations=4,
            loss_function="MAE",
            task_type="CPU",
            verbose=0,
            allow_writing_files=False,  # otherwise catboost_info/ lands in /kaggle/working
        )
        model.fit(X, y)
        return f"{catboost.__version__} MAE/CPU ok"

    check("cap", "catboost MAE (cpu)", cat_mae, requires="catboost")

    # ---- numba: 14th/15th triplet imbalance ------------------------------------------
    def numba_jit() -> str:
        import numba
        import numpy as np

        @numba.njit(parallel=True)
        def total(x):
            acc = 0.0
            for i in numba.prange(x.shape[0]):
                acc += x[i]
            return acc

        val = total(np.arange(1000, dtype=np.float64))
        return f"{numba.__version__} njit+prange ok (sum={val:.0f})"

    check("cap", "numba njit+prange", numba_jit, requires="numba")

    # ---- h5py: hyd's per-day h5 loading trick ----------------------------------------
    def h5_roundtrip() -> str:
        import h5py
        import numpy as np

        path = "/tmp/_probe.h5"
        arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        with h5py.File(path, "w") as fh:
            fh.create_dataset("data/features", data=arr)
        with h5py.File(path, "r") as fh:
            got = np.array(fh["data"]["features"], dtype=np.float32)
        assert got.shape == (3, 4)
        os.remove(path)
        return f"{h5py.__version__} per-day feature file round-trip ok"

    check("cap", "h5py dataset io", h5_roundtrip, requires="h5py")

    # ---- scipy: 15th's ATM call price estimate ---------------------------------------
    def scipy_norm() -> str:
        from scipy.stats import norm

        return f"norm.cdf(0)={norm.cdf(0):.4f} (15th used it for the ATM call estimate)"

    check("cap", "scipy.stats.norm", scipy_norm, requires="scipy")

    # ---- pandas: the fallback path ---------------------------------------------------
    def pandas_groupby() -> str:
        import numpy as np
        import pandas as pd

        df = pd.DataFrame(
            {
                "date_id": [0, 0, 0, 0],
                "stock_id": [0, 0, 1, 1],
                "w": [1.0, 2.0, 1.0, 2.0],
                "p": [1.0, 2.0, 3.0, 4.0],
            }
        )
        df["wmean"] = df.groupby(["date_id", "stock_id"])["p"].transform("sum") / df.groupby(
            ["date_id", "stock_id"]
        )["w"].transform("sum")
        df["gdiff"] = df.groupby("stock_id")["p"].diff()
        df["roll"] = df.groupby(["date_id", "stock_id"])["p"].transform(
            lambda s: s.rolling(2, min_periods=1).mean()
        )
        assert df["gdiff"].isna().sum() == 2
        return f"pandas {pd.__version__} groupby.transform/diff/rolling ok"

    check("cap", "pandas groupby/rolling", pandas_groupby, requires="pandas", critical=True)

    # ---- float32 discipline ----------------------------------------------------------
    def float32_promotion() -> str:
        import numpy as np
        import pandas as pd

        f32 = np.array([1.0, 2.0], dtype=np.float32)
        f64 = np.array([1.0, 2.0], dtype=np.float64)
        df = pd.DataFrame({"a": f32, "b": f64})
        observed = {
            "pd(f32)*pyfloat": str((df["a"] * 2.0).dtype),
            "pd(f32)*pd(f64)": str((df["a"] * df["b"]).dtype),
            "pd(f32)/groupby_sum": str(df.groupby([0, 0])["a"].transform("sum").dtype),
            "np(f32)*f64arr": str((f32 * f64).dtype),
        }
        try:
            import polars as pl

            frame = pl.DataFrame({"x": f32})
            out = frame.select(
                (pl.col("x") * 2.0).alias("times_float_literal"),
                (pl.col("x") / pl.col("x").first()).alias("ratio"),
            )
            observed["pl(Float32)*2.0"] = str(out.schema["times_float_literal"])
            observed["pl(Float32)/first"] = str(out.schema["ratio"])
        except ImportError:
            pass
        return " ".join(f"{k}={v}" for k, v in observed.items()) + "  (anything != float32/Float32 doubles memory)"

    check("cap", "float32 promotion map", float32_promotion, requires="pandas")


# --------------------------------------------------------------------------------------
# 3. data contract
# --------------------------------------------------------------------------------------
MARKERS = ("public_timeseries_testing_util.py", "optiver2023", "train.csv")


def find_competition_dir() -> str | None:
    override = os.environ.get("PROBE_DATA_DIR")
    if override:
        return os.path.abspath(override)
    roots = ["/kaggle/input/competitions", "/kaggle/input", "data"]
    for root in roots:
        for depth in range(1, 5):
            for cand in sorted(glob.glob(os.path.join(root, *(["*"] * depth)))):
                if os.path.isdir(cand) and any(os.path.exists(os.path.join(cand, m)) for m in MARKERS):
                    return cand
    return None


def section_data(data_dir: str | None) -> dict:
    log("")
    log("=" * 78)
    log("3. DATA CONTRACT")
    log("=" * 78)
    info: dict = {"data_dir": data_dir}
    if data_dir is None:
        record("data", "competition dir", False, "not found under /kaggle/input")
        return info
    record("data", "competition dir", True, data_dir)
    record("data", "contents", True, ", ".join(sorted(os.listdir(data_dir))))

    sos = sorted(glob.glob(os.path.join(data_dir, "**", "*.so"), recursive=True))
    record("data", "shared objects", True, ", ".join(os.path.basename(p) for p in sos) or "none")

    sys.path.insert(0, os.path.join(data_dir, "optiver2023"))
    sys.path.insert(0, data_dir)
    try:
        import optiver2023

        record("data", "optiver2023 import", True, optiver2023.__file__, critical=True)
    except Exception as exc:  # noqa: BLE001
        record("data", "optiver2023 import", False, _short_tb(exc), critical=True)

    train_csv = os.path.join(data_dir, "train.csv")
    if not os.path.exists(train_csv):
        record("data", "train.csv", False, "missing")
        return info
    record("data", "train.csv size", True, _human(os.path.getsize(train_csv)))

    try:
        import pandas as pd

        head = pd.read_csv(train_csv, nrows=5)
        record("data", "train columns", True, ", ".join(head.columns))
        record("data", "train dtypes (head)", True, str(dict(head.dtypes.astype(str))))
    except Exception as exc:  # noqa: BLE001
        record("data", "train columns", False, f"{type(exc).__name__}: {exc}")

    train_dtypes = {}
    try:
        import pandas as pd

        train_dtypes = dict(pd.read_csv(train_csv, nrows=5).dtypes.astype(str))
    except Exception:  # noqa: BLE001
        pass

    try:
        import pandas as pd

        cols = [c for c in ("date_id", "target", "far_price", "near_price") if c in head.columns]
        small = pd.read_csv(train_csv, usecols=cols)
        if "target" in small:
            miss = small["target"].isna()
            bad_days = sorted(small.loc[miss, "date_id"].unique().tolist())
            record(
                "data",
                "target NaN rows",
                True,
                f"{int(miss.sum()):,} ({miss.mean():.2%}) on date_id {bad_days[:5]}"
                f"{'...' if len(bad_days) > 5 else ''} -> drop before fit",
            )
            info["target_nan_days"] = [int(d) for d in bad_days]
        for c in ("far_price", "near_price"):
            if c in small:
                record("data", f"{c} NaN", True, f"{small[c].isna().mean():.2%} missing")
        del small
    except Exception as exc:  # noqa: BLE001
        record("data", "NaN profile", False, _short_tb(exc))

    for name in ("test.csv", "revealed_targets.csv", "sample_submission.csv"):
        path = os.path.join(data_dir, "example_test_files", name)
        if os.path.exists(path):
            try:
                import pandas as pd

                df = pd.read_csv(path)
                record(
                    "data",
                    f"example {name}",
                    True,
                    f"{df.shape} cols={list(df.columns)}",
                )
                if name == "test.csv":
                    info["example_test_rounds"] = int(df["time_id"].nunique())
                    info["example_test_rows"] = int(len(df))
                    test_dtypes = {c: str(t) for c, t in df.dtypes.items()}
                    record("data", "example test dtypes", True, str(test_dtypes))
                    mismatch = {
                        c: f"train={train_dtypes[c]} test={test_dtypes[c]}"
                        for c in test_dtypes
                        if c in train_dtypes and train_dtypes[c] != test_dtypes[c]
                    }
                    record(
                        "data",
                        "train/test dtype mismatch",
                        not mismatch,
                        (str(mismatch) if mismatch else
                         "none here, but the real rerun test set is float32 -> cast to float32 early"),
                    )
            except Exception as exc:  # noqa: BLE001
                record("data", f"example {name}", False, f"{type(exc).__name__}: {exc}")
    return info


# --------------------------------------------------------------------------------------
# 4. cost model
# --------------------------------------------------------------------------------------
def section_cost(data_dir: str, info: dict) -> None:
    log("")
    log("=" * 78)
    log("4. COST MODEL  (measured on a real slice, extrapolated to a full run)")
    log("=" * 78)
    if os.environ.get("PROBE_SKIP_HEAVY"):
        record("cost", "cost model", None, "skipped via PROBE_SKIP_HEAVY")
        return

    train_csv = os.path.join(data_dir, "train.csv")
    df = None

    try:
        import polars as pl

        with timed("read train.csv (polars)"):
            df = pl.read_csv(train_csv, try_parse_dates=False)
        record("cost", "train rows/days", True, f"{df.height:,} rows, {df['date_id'].n_unique()} days")
        info["train_rows"] = int(df.height)
        info["train_days"] = int(df["date_id"].n_unique())

        BASE = ["imbalance_size", "matched_size", "bid_size", "ask_size"]
        n_base = 2 * len(BASE)
        with timed("polars: 4 feature families on all data"):
            out = df.with_columns(
                [
                    (pl.col(c) / pl.col(c).first())
                    .over(["date_id", "stock_id"])
                    .cast(pl.Float32)
                    .alias(f"{c}_first_ratio")
                    for c in BASE
                ]
                + [
                    (rolling_mean(pl.col(c), 20) / pl.col(c))
                    .over(["date_id", "stock_id"])
                    .cast(pl.Float32)
                    .alias(f"{c}_roll_ratio")
                    for c in BASE
                ]
            )
        record("cost", "feature matrix", True, f"{out.height:,} x {n_base} float32")
        del out
        gc.collect()
    except Exception as exc:  # noqa: BLE001
        record("cost", "polars cost model", False, _short_tb(exc))

    try:
        import pandas as pd

        with timed("read train.csv (pandas)"):
            pd_df = pd.read_csv(train_csv)
        record("cost", "pandas train frame", True, _human(pd_df.memory_usage(deep=True).sum()))
        del pd_df
        gc.collect()
    except Exception as exc:  # noqa: BLE001
        record("cost", "pandas cost model", False, _short_tb(exc))

    # ---- model fit cost on the last 100 days ----------------------------------------
    try:
        import numpy as np

        days = info.get("train_days") or 500
        slice_days = min(100, days)
        wanted = (
            "imbalance_size", "matched_size", "bid_size", "ask_size",
            "wap", "reference_price", "bid_price", "ask_price",
        )
        if df is not None:  # polars path
            feats = [c for c in wanted if c in df.columns]
            last = df.filter(df["date_id"] > df["date_id"].max() - slice_days)
            X = np.asarray(last.select(feats).to_numpy(), dtype=np.float32)
            y = np.asarray(last["target"].to_numpy(), dtype=np.float32)
        else:  # pandas fallback, used when polars is missing
            import pandas as pd

            raw = pd.read_csv(train_csv)
            feats = [c for c in wanted if c in raw.columns]
            raw = raw[raw["date_id"] > raw["date_id"].max() - slice_days]
            X = raw[feats].to_numpy(dtype=np.float32)
            y = raw["target"].to_numpy(dtype=np.float32)
        n_raw = int(X.shape[0])
        keep = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X, y = X[keep], y[keep]
        rows = int(X.shape[0])
        record(
            "cost",
            "fit slice",
            True,
            f"{rows:,}/{n_raw:,} rows x {len(feats)} feats, {slice_days} days "
            f"(dropped {n_raw - rows:,} rows with NaN target/feature)",
        )

        lgb_model = None
        try:
            import lightgbm as lgb

            with timed("lightgbm fit (200 trees, slice)"):
                lgb_model = lgb.LGBMRegressor(
                    n_estimators=200, objective="regression_l1", verbose=-1
                ).fit(X, y)
        except Exception as exc:  # noqa: BLE001
            record("cost", "lightgbm fit", False, _short_tb(exc))

        try:
            import xgboost as xgb

            with timed("xgboost hist fit (200 trees, slice)"):
                xgb.XGBRegressor(
                    n_estimators=200, tree_method="hist", objective="reg:absoluteerror"
                ).fit(X, y)
        except Exception as exc:  # noqa: BLE001
            record("cost", "xgboost fit", False, _short_tb(exc))

        if lgb_model is not None:
            with timed("predict one round (200 rows)"):
                for _ in range(50):
                    lgb_model.predict(X[:200])
            per_round = TIMINGS["predict one round (200 rows)"] / 50
            rounds = info.get("example_test_rounds") or 1000
            record(
                "cost",
                "predict budget",
                True,
                f"{per_round * 1000:.2f} ms/round -> {per_round * rounds:.2f}s for {rounds} rounds",
            )

        train_days = days
        scale = train_days / slice_days
        fit_slice = TIMINGS.get("lightgbm fit (200 trees, slice)")
        if fit_slice:
            # LGB cost is roughly linear in rows x features x trees, so publish the unit cost
            trees = 200
            unit_ns = fit_slice / (rows * len(feats) * trees) * 1e9
            record(
                "cost",
                "extrapolated refit",
                True,
                f"x{scale:.1f} rows -> ~{fit_slice * scale:.0f}s per refit "
                f"(lightgbm, {trees} trees, {len(feats)} feats); "
                f"2 refits ~{2 * fit_slice * scale / 60:.1f} min, 5 refits ~{5 * fit_slice * scale / 60:.1f} min",
            )
            record(
                "cost",
                "unit cost",
                True,
                f"{unit_ns:.2f} ns per (row x feature x tree) = "
                f"{unit_ns * 5_237_980 * 157 * 1000 / 1e9:.0f}s for 5.24M rows x 157 feats x 1000 trees",
            )
            info["fit_seconds_slice"] = fit_slice
            info["extrapolation_factor"] = scale
            info["lgb_ns_per_row_feat_tree"] = unit_ns

        del X, y
        gc.collect()
    except Exception as exc:  # noqa: BLE001
        record("cost", "model cost model", False, _short_tb(exc))

    # hyd's trick: one file per day, loaded day by day, to bound peak memory
    try:
        import numpy as np

        rows_per_day = 200 * 55  # 200 stocks x 55 buckets
        n_feat = 300
        day = np.random.RandomState(0).rand(rows_per_day, n_feat).astype(np.float32)
        day_mb = day.nbytes / 2**20
        try:
            import h5py

            with timed(f"h5 write one day ({rows_per_day}x{n_feat} f32, {day_mb:.0f}MB)"):
                with h5py.File("/tmp/_probe_day.h5", "w") as fh:
                    fh.create_dataset("data/features", data=day)
            with timed("h5 read one day"):
                for _ in range(5):
                    with h5py.File("/tmp/_probe_day.h5", "r") as fh:
                        back = np.array(fh["data"]["features"], dtype=np.float32)
            TIMINGS["h5 read one day"] /= 5
            assert back.shape == day.shape
            per_day = TIMINGS.get("h5 read one day", 0)
            record(
                "cost",
                "per-day h5 loading",
                True,
                f"{per_day * 1000:.2f} ms/day (warm page cache) -> {per_day * 480:.1f}s for 480 days; "
                f"peak memory = one day ({day_mb:.0f}MB) instead of "
                f"{day_mb * 480 / 1024:.1f}GB",
            )
            os.remove("/tmp/_probe_day.h5")
        except ImportError:
            record("cost", "per-day h5 loading", None, "h5py not installed")
        del day
        gc.collect()
    except Exception as exc:  # noqa: BLE001
        record("cost", "h5 throughput", False, _short_tb(exc))


# --------------------------------------------------------------------------------------
# 5. competition API
# --------------------------------------------------------------------------------------
def section_api(data_dir: str | None) -> bool:
    log("")
    log("=" * 78)
    log("5. COMPETITION API CONTRACT")
    log("=" * 78)
    if data_dir is None:
        record("api", "iter_test", False, "no data dir")
        return False

    sys.path.insert(0, os.path.join(data_dir, "optiver2023"))
    sys.path.insert(0, data_dir)
    api_ok = False
    try:
        import optiver2023

        env = optiver2023.make_env()
        rounds = 0
        per_round_rows = set()
        revealed_sizes = set()
        t_start = time.perf_counter()
        for test, revealed, sample in env.iter_test():
            rounds += 1
            per_round_rows.add(int(len(test)))
            revealed_sizes.add(int(len(revealed)))
            if rounds <= 2:
                record("api", f"round {rounds}", True, f"test {test.shape} revealed {revealed.shape} sub {sample.shape}")
                record("api", f"round {rounds} test dtypes", True, str(dict(test.dtypes.astype(str))))
                record("api", f"round {rounds} cols", True, ", ".join(test.columns))
                if "currently_scored" in test.columns:
                    record(
                        "api",
                        f"round {rounds} currently_scored",
                        True,
                        str(test["currently_scored"].value_counts().to_dict()),
                    )
                if len(revealed):
                    record("api", f"round {rounds} revealed cols", True, ", ".join(revealed.columns))
            sample["target"] = 0.0
            env.predict(sample)
        elapsed = time.perf_counter() - t_start
        record("api", "iter_test rounds", True, f"{rounds} rounds in {elapsed:.1f}s")
        record("api", "rows per round", True, f"{sorted(per_round_rows)}")
        record("api", "revealed sizes", True, f"{sorted(revealed_sizes)} (11,000 = a full day boundary)")
        record("api", "submission.csv", os.path.exists("submission.csv"), "written by env.predict")
        api_ok = True
    except Exception as exc:  # noqa: BLE001
        record("api", "iter_test", False, _short_tb(exc), critical=True)

    if not os.path.exists("submission.csv"):
        try:
            import pandas as pd

            fallback = pd.read_csv(os.path.join(data_dir, "example_test_files", "sample_submission.csv"))
            fallback["target"] = 0.0
            fallback.to_csv("submission.csv", index=False)
            record("api", "fallback submission", True, f"{fallback.shape} from sample_submission")
        except Exception as exc:  # noqa: BLE001
            record("api", "fallback submission", False, _short_tb(exc))
    return api_ok


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    section_identity()
    section_packages()
    section_capabilities()
    data_dir = find_competition_dir()
    info = section_data(data_dir)
    if data_dir:
        section_cost(data_dir, info)
    api_ok = section_api(data_dir)

    log("")
    log("=" * 78)
    log("6. SUMMARY")
    log("=" * 78)
    fails = [r for r in RESULTS if r["ok"] is False]
    blockers = [r for r in fails if r["critical"]]
    skips = [r for r in RESULTS if r["ok"] is None]
    passes = [r for r in RESULTS if r["ok"] is True]
    log(
        f"checks: {len(passes)} pass, {len(fails)} fail ({len(blockers)} blocking), "
        f"{len(skips)} info/skip"
    )
    if blockers:
        log("BLOCKING (the pinned recipe cannot run):")
        for r in blockers:
            log(f"  ! [{r['section']}] {r['name']}: {r['detail']}")
    minor = [r for r in fails if not r["critical"]]
    if minor:
        log("non-blocking failures (optional deps / this host only):")
        for r in minor:
            log(f"    [{r['section']}] {r['name']}: {r['detail']}")
    log("timings: " + ", ".join(f"{k}={v:.2f}s" for k, v in TIMINGS.items()))

    report = {
        "data": info,
        "api_ok": api_ok,
        "timings": TIMINGS,
        "failures": fails,
        "results": RESULTS,
        "total_seconds": time.perf_counter() - t0,
    }
    out_dir = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
    report_path = os.path.join(out_dir, "probe_report.json")
    with open(report_path, "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    log(f"PROBE_RESULT api_ok={api_ok} fails={len(fails)} blocking={len(blockers)} report={report_path}")
    log(f"total {report['total_seconds']:.1f}s")


if __name__ == "__main__":
    main()
