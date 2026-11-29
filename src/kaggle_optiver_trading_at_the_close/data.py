"""Single entry point for the competition data.

Everything else (features, models, kernels) reaches the data through one object::

    from kaggle_optiver_trading_at_the_close.data import DATA

    DATA.train(columns=["date_id", "seconds_in_bucket", "wap", "target"])
    DATA.example_test()

so file locations, the CSV parsing quirks and the parquet cache live in one place.

Two things this module exists to get right:

* ``far_price`` and ``near_price`` are null for the first 290 seconds, i.e. for the
  first hundred rows of ``train.csv``. Polars infers dtypes from a 100-row sample, so
  a plain ``read_csv`` types both columns as *strings* and only blows up later, mid
  feature pipeline. Every read here passes ``infer_schema_length=None``.
* ``train.csv`` is 640 MB of text; the cache turns repeated loads into a column
  projection over parquet (``train(columns=[...])`` never touches the other columns).

Dtypes are kept exactly as stored (float64): the feature layer is what casts to
float32, because that is where the memory budget is decided.
"""

import os
import time
from functools import cached_property
from pathlib import Path
from typing import ClassVar

import polars as pl

__all__ = ["DATA"]

_REPO = Path(__file__).resolve().parents[2]
_KAGGLE = Path("/kaggle/input/competitions/optiver-trading-at-the-close")


class _Data:
    """Lazily resolved access to the competition data, cached as parquet.

    Locations are resolved on first use, not at import, so importing this module
    never fails just because no data directory is mounted.
    """

    #: name -> path relative to the data directory
    _SOURCES: ClassVar[dict[str, str]] = {
        "train": "train.csv",
        "example_test": "example_test_files/test.csv",
        "example_revealed": "example_test_files/revealed_targets.csv",
        "example_sample_submission": "example_test_files/sample_submission.csv",
    }

    #: Columns of ``train.csv``, in file order.
    TRAIN_COLUMNS = (
        "stock_id",
        "date_id",
        "seconds_in_bucket",
        "imbalance_size",
        "imbalance_buy_sell_flag",
        "reference_price",
        "matched_size",
        "far_price",
        "near_price",
        "bid_price",
        "bid_size",
        "ask_price",
        "ask_size",
        "wap",
        "target",
        "time_id",
        "row_id",
    )

    @cached_property
    def dir(self) -> Path:
        """Directory holding ``train.csv``: ``$OPTIVER_DATA``, Kaggle input, or ./data."""
        candidates = (
            [Path(os.environ["OPTIVER_DATA"])] if "OPTIVER_DATA" in os.environ else []
        )
        candidates += [_KAGGLE, _REPO / "data"]
        for path in candidates:
            if (path / self._SOURCES["train"]).exists():
                return path
        raise FileNotFoundError(
            "no data directory found; tried "
            + ", ".join(str(p) for p in candidates)
            + " (set OPTIVER_DATA to override)"
        )

    @cached_property
    def cache_dir(self) -> Path | None:
        """Where parquet copies live, or ``None`` when nowhere is writable."""
        if "OPTIVER_CACHE" in os.environ:
            cache = Path(os.environ["OPTIVER_CACHE"])
        elif self.dir == _KAGGLE:  # read-only input; keep the cache next to the kernel
            cache = Path("/kaggle/working/cache")
        else:
            cache = self.dir / "cache"
        try:
            cache.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
        return cache if os.access(cache, os.W_OK) else None

    @property
    def train_columns(self) -> tuple[str, ...]:
        """Column names ``train()`` can select, without loading anything."""
        return self.TRAIN_COLUMNS

    def train(
        self, columns: list[str] | None = None, *, drop_unlabeled: bool = False
    ) -> pl.DataFrame:
        """The 5.24M-row training panel, one row per stock-second.

        ``drop_unlabeled`` removes the 88 rows whose ``target`` is missing; training
        needs them gone, EDA usually does not. They are stored as ``NaN``, not null,
        so ``drop_nulls`` would silently keep them -- hence the ``is_finite`` test.
        """
        df = self._read("train", columns)
        if drop_unlabeled:
            df = df.filter(pl.col("target").is_finite())
        return df

    def example_test(self) -> pl.DataFrame:
        """Three days of test rows: what ``iter_test`` yields, 200 rows at a time."""
        return self._read("example_test")

    def example_revealed(self) -> pl.DataFrame:
        """Targets revealed at day boundaries.

        ``date_id`` is the day the row is delivered on; the target belongs to
        ``revealed_date_id``. Join on ``revealed_time_id``, never on ``date_id``.
        """
        return self._read("example_revealed")

    def example_sample_submission(self) -> pl.DataFrame:
        """``row_id`` -> ``target`` skeleton the kernel must fill."""
        return self._read("example_sample_submission")

    def build_cache(
        self, force: bool = False
    ) -> list[tuple[str, int, int, float, float, float]]:
        """Rebuild stale parquet files; returns ``(name, rows, cols, read_s, write_s, MB)``."""
        rows = []
        for name in self._SOURCES:
            try:
                src = self._source(name)
            except FileNotFoundError:
                continue
            cached = self.cache_dir / f"{name}.parquet" if self.cache_dir else None
            if cached is None:
                continue
            if (
                not force
                and cached.exists()
                and cached.stat().st_mtime >= src.stat().st_mtime
            ):
                continue
            t0 = time.perf_counter()
            df = pl.read_csv(src, infer_schema_length=None)
            t_read = time.perf_counter() - t0
            self._write(df, cached)
            rows.append(
                (
                    name,
                    df.height,
                    df.width,
                    t_read,
                    time.perf_counter() - t0,
                    cached.stat().st_size / 2**20,
                )
            )
        return rows

    def _source(self, name: str) -> Path:
        src = self.dir / self._SOURCES[name]
        if not src.exists():
            raise FileNotFoundError(src)
        return src

    def _read(self, name: str, columns: list[str] | None = None) -> pl.DataFrame:
        """Load one source, through the parquet cache when it is fresh."""
        src = self._source(name)
        cached = self.cache_dir / f"{name}.parquet" if self.cache_dir else None
        if cached and cached.exists() and cached.stat().st_mtime >= src.stat().st_mtime:
            return pl.read_parquet(cached, columns=columns)

        df = pl.read_csv(src, columns=columns, infer_schema_length=None)
        if cached:
            self._write(df, cached)
        return df

    @staticmethod
    def _write(df: pl.DataFrame, cached: Path) -> None:
        tmp = cached.with_suffix(".parquet.tmp")
        df.write_parquet(tmp, compression="zstd")
        tmp.replace(cached)  # atomic: a killed write never leaves a usable half file


DATA = _Data()


def _main() -> None:
    print(f"data:  {DATA.dir}\ncache: {DATA.cache_dir}\n")
    built = DATA.build_cache()
    if not built:
        print("cache is up to date")
    for name, n_rows, n_cols, t_read, t_write, mb in built:
        print(
            f"{name:<28} {n_rows:>9,} rows {n_cols:>2} cols  "
            f"csv {t_read:5.1f}s -> parquet {t_write:4.1f}s  {mb:6.1f} MB"
        )


if __name__ == "__main__":
    _main()
