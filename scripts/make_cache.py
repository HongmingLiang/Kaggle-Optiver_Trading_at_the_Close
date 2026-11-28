#!/usr/bin/env python
"""Convert the competition CSV files to a parquet cache so that the 612 MB
train.csv is not parsed again on every run.

Usage:
    uv run python scripts/make_cache.py          # incremental: rebuild only when stale
    uv run python scripts/make_cache.py --force  # always rebuild

The cache lives in data/cache/ (already covered by .gitignore).
"""

import argparse
import time
from pathlib import Path

import pandas as pd

DATA = Path("data")
CACHE = DATA / "cache"

SOURCES = [
    DATA / "train.csv",
    DATA / "example_test_files" / "test.csv",
    DATA / "example_test_files" / "revealed_targets.csv",
    DATA / "example_test_files" / "sample_submission.csv",
]


def convert(src: Path, force: bool) -> None:
    dst = CACHE / f"{src.stem}.parquet"
    if dst.exists() and not force and dst.stat().st_mtime >= src.stat().st_mtime:
        print(f"skipping {src.name} (cache is up to date)")
        return

    t0 = time.time()
    df = pd.read_csv(src)
    t_read = time.time() - t0

    t0 = time.time()
    df.to_parquet(dst, index=False)
    t_write = time.time() - t0

    print(
        f"{src.name:<24} {df.shape[0]:>9,} rows {df.shape[1]:>2} cols  "
        f"csv {t_read:5.1f}s -> parquet {t_write:4.1f}s  "
        f"{dst.stat().st_size / 2**20:6.1f} MB"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild even if the cache is fresh")
    args = parser.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)
    missing = [s for s in SOURCES if not s.exists()]
    if missing:
        raise SystemExit("missing source files: " + ", ".join(str(m) for m in missing))

    for src in SOURCES:
        convert(src, args.force)

    print(f"\ncache directory: {CACHE.resolve()}")


if __name__ == "__main__":
    main()