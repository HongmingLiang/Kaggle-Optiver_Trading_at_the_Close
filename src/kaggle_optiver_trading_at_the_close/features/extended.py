"""Factors taken from the four archived writeups (``docs/writeups/``).

Mapping, writeup -> here:

* 1st ``hyd`` "Magic Features" #1: ``{col}_group_first_ratio`` and
  ``{col}_group_expanding_mean`` over ``(date_id, seconds_in_bucket_group,
  stock_id)``. Its group key is the 300/480 split, so the trailing aggregates here
  never cross the 15:55 data-source switch (``docs/eda-findings.md`` §1).
* 1st ``hyd`` "Magic Features" #2: ``{col}_seconds_in_bucket_group_rank`` over
  ``(date_id, seconds_in_bucket)`` -- cross-sectional ranks.
* 1st ``hyd`` rolling features are *ratios*, ``rolling_mean(col) / col`` -- hence
  ``wap_ratio_60`` rather than a smoothed price level.
* 9th ``ADAM``: "diff features on different time window" -- the ``*_chg_30`` set.
* 14th ``clash royale``: "features based on revealed targets, lags 1,2,3 grouped by
  stock_id and seconds_in_bucket" (their CV -0.005) -- ``prev_target_*``.
* 14th also measured that long rolling windows hurt the LB and that grouping them by
  ``(date_id, stock_id)`` beats ``stock_id`` (+0.003); 15th dropped most rolling
  features including the rolling z-score. That is why ``smooth`` uses a 60 s window,
  adds the stage key to the group, and never standardises by a rolling moment.

The stage-3 interactions live in ``basic.time`` with ``seconds``, since given
``seconds`` the stage id and its dummies carry no information of their own.

Two rules the frame must already satisfy, because every family below reuses
``build_frame``'s ordering (rows arrive as date -> seconds_in_bucket -> stock):

* sorted by ``(date_id, seconds_in_bucket, stock_id)``;
* ``target`` present when the ``reveal`` family runs (train only; at prediction time
  the same numbers come from ``revealed_targets``).
"""

from __future__ import annotations

import polars as pl

from .expr import book_imb, dev, div, mid_dev, rel_imb, stage_key
from .family import FeatureFamily, Frame

CROSS_KEYS = ["date_id", "seconds_in_bucket"]
POOL_KEYS = ["stock_id", "seconds_in_bucket"]

WINDOW = 6      # rows per window = 60 s: short on purpose, see ``smooth``
MIN_ROWS = 3


def stage_keys() -> list:
    """Grouping keys for stage-local windows: 15:50 / 15:55 / 15:58 are never crossed."""
    return ["date_id", "stock_id", stage_key()]


def cross(df: Frame) -> Frame:
    """Cross-sectional position of a stock at one instant (hyd magic #2).

    A rank in ``(0, 1]`` is also the quantile expression ``rel_imb`` needs: EDA §3.5
    shows its predictability sits in the extreme 10% and reverses in the middle 80%,
    which a tree can only find if it is handed the rank, not the raw level.
    """
    out = [
        div(x().rank("average").over(CROSS_KEYS), pl.len().over(CROSS_KEYS))
        .cast(pl.Float32)
        .alias(f"{name}_rank")
        for name, x in (
            ("book_imb", book_imb),
            ("rel_imb", rel_imb),
            ("dev", dev),
            ("mid_dev", mid_dev),
        )
    ]
    out.append((dev() - dev().mean().over(CROSS_KEYS)).cast(pl.Float32).alias("dev_ws"))
    return df.select(out)


def aggregate(df: Frame) -> Frame:
    """Where this instant sits inside its own stage (hyd magic #1).

    ``first`` is the first bucket of the stage group, ``trail`` an expanding mean
    over the group (``rolling_mean(30)`` covers the longest stage, 30 buckets), so
    both stay indoors of the stage boundary by construction.
    """
    keys = stage_keys()
    out = []
    for name, x in (("dev", dev), ("book_imb", book_imb), ("rel_imb", rel_imb)):
        first = x().first().over(keys)
        trail = x().rolling_mean(30, min_periods=1).over(keys)
        out += [
            div(first, x()).cast(pl.Float32).alias(f"{name}_first_ratio"),
            div(trail, x()).cast(pl.Float32).alias(f"{name}_trail_ratio"),
        ]
    return df.select(out)


def change(df: Frame) -> Frame:
    """30-second change, blanked when the window would cross a stage boundary."""
    key = stage_key()
    same_stage = key == key.shift(3).over(["stock_id", "date_id"])
    out = []
    for name, x in (("rel_imb", rel_imb), ("dev", dev), ("book_imb", book_imb)):
        diff = x() - x().shift(3).over(["stock_id", "date_id"])
        out.append(pl.when(same_stage).then(diff).cast(pl.Float32).alias(f"{name}_chg_30"))
    return df.select(out)


def reveal(df: Frame) -> Frame:
    """Yesterday's realised target at the same stock and bucket (14th place).

    Legal at prediction time: ``revealed_targets`` delivers the whole previous day
    at the day boundary. Null on the first training day, where nothing is known.
    """
    out = df.select(
        [
            pl.col("target")
            .shift(k)
            .over(POOL_KEYS)
            .cast(pl.Float32)
            .alias(f"prev_target_{k}")
            for k in (1, 2, 3)
        ]
    )
    # Mean of the three is the smoothed level; lag1 - lag3 is the day-over-day drift.
    # ``mean_horizontal`` skips nulls, so the first two training days still get a
    # (thinner) average rather than a hole.
    return out.with_columns(
        pl.mean_horizontal(["prev_target_1", "prev_target_2", "prev_target_3"])
        .cast(pl.Float32)
        .alias("prev_target_ma_3"),
        (pl.col("prev_target_1") - pl.col("prev_target_3"))
        .cast(pl.Float32)
        .alias("prev_target_trend"),
    )


def smooth(df: Frame) -> Frame:
    """Trailing 60 s mean/std per (stock, day, stage), plus each level's residual.

    Three writeup findings shape this family:

    * 14th: "rolling features over a window x where x is large ... made CV better but
      worsened LB"; 15th: "most rolling features I introduced caused a drop in LB, so
      I omitted those such as ... rolling z-score". Hence the short window (60 s) and
      no rolling z-score anywhere -- the z-score in ``xs`` is cross-sectional, which
      is a different object (one number per stock per instant, not per stock over
      time).
    * 14th: grouping rolling features by ``(date_id, stock_id)`` rather than
      ``stock_id`` was worth +0.003. Adding the stage key keeps every window inside a
      single liquidity regime, which is the same rule ``change`` obeys.
    * 1st hyd's rolling feature is a *ratio* (``rolling_mean(col)/col``): the
      dimensionless part. For signed features the analogue is the difference, so each
      level here is paired with ``*_resid = x - ma(x)``. The level is what the tree
      can already reconstruct from ``x`` alone; the residual is what it cannot.
    """
    keys = stage_keys()
    levels = {"dev": dev, "book_imb": book_imb, "rel_imb": rel_imb, "mid_dev": mid_dev}
    rolled = df.with_columns(
        [
            x().rolling_mean(WINDOW, min_periods=MIN_ROWS).over(keys).alias(f"{name}_ma_60")
            for name, x in levels.items()
        ]
        + [
            x().rolling_std(WINDOW, min_periods=MIN_ROWS + 1).over(keys).alias(f"{name}_sd_60")
            for name, x in (("dev", dev), ("book_imb", book_imb))
        ]
    )
    return rolled.select(
        [
            pl.col(f"{name}_ma_60").cast(pl.Float32) for name in levels
        ]
        + [
            pl.col(f"{name}_sd_60").cast(pl.Float32) for name in ("dev", "book_imb")
        ]
        + [
            (x() - pl.col(f"{name}_ma_60")).cast(pl.Float32).alias(f"{name}_resid")
            for name, x in (("dev", dev), ("book_imb", book_imb), ("mid_dev", mid_dev))
        ]
        + [
            # 1st hyd's exact form: rolling_mean(col) / col. Kept for the price level
            # only: it measures the price against its own recent path, whereas ``dev``
            # measures it against the reference price, so it is the one smoothed price
            # feature that is not a duplicate (max |rank corr| with the other 56: 0.30).
            div(
                pl.col("wap").rolling_mean(WINDOW, min_periods=MIN_ROWS).over(keys),
                pl.col("wap"),
            )
            .cast(pl.Float32)
            .alias("wap_ratio_60")
        ]
    )


def cross_section(df: Frame) -> Frame:
    """Market aggregates and dispersion normalisation.

    ``mkt_imb`` and ``xs_disp`` are constant inside a cross-section by construction:
    they describe the round, not the stock. Post-processing subtracts the weighted
    cross-sectional mean from every prediction, so a round-constant feature can only
    matter through interactions -- expect ~0 IC and let the A/B decide. ``imb_vs_mkt``
    is the form that survives centring, which is why both are emitted.
    """
    sd = dev().std().over(CROSS_KEYS)
    return df.select(
        book_imb().mean().over(CROSS_KEYS).cast(pl.Float32).alias("mkt_imb"),
        (book_imb() - book_imb().mean().over(CROSS_KEYS))
        .cast(pl.Float32)
        .alias("imb_vs_mkt"),
        div(dev(), sd).cast(pl.Float32).alias("dev_z"),
        sd.cast(pl.Float32).alias("xs_disp"),
    )


def interact(df: Frame) -> Frame:
    """Products with liquidity, size and the clock.

    9th place's price pressure is exactly this shape (``(ask - bid) * imbalance_size *
    flag``); the difference is that the magnitudes here are normalised first, so the
    product is not just "big stocks are big". ``clock`` is the position inside the
    current stage in ``[0, 1]``: stage 3 is only 60 s long, so raw seconds would make
    the same slope mean three different things.

    Measured caveat: every column here rank-correlates at 0.91-0.99 with the level it
    was built from, because depth / notional / spread move slowly per stock. A tree
    already composes interactions from two consecutive splits, so treat these as
    depth-savers to be A/B'd, not as new axes.
    """
    sib = pl.col("seconds_in_bucket")
    start = pl.when(sib <= 290).then(0).when(sib <= 470).then(300).otherwise(480)
    length = pl.when(sib <= 290).then(290).when(sib <= 470).then(170).otherwise(60)
    clock = (sib - start) / length
    depth = (pl.col("bid_size") + pl.col("ask_size")).log1p()
    notional = (pl.col("matched_size") * pl.col("reference_price") + 1).log()
    spread = div(
        pl.col("ask_price") - pl.col("bid_price"),
        (pl.col("ask_price") + pl.col("bid_price")) / 2,
    )
    return df.select(
        (dev() * depth).cast(pl.Float32).alias("dev_x_depth"),
        (book_imb() * depth).cast(pl.Float32).alias("imb_x_depth"),
        (dev() * notional).cast(pl.Float32).alias("dev_x_notional"),
        (dev() * clock).cast(pl.Float32).alias("dev_x_clock"),
        (book_imb() * clock).cast(pl.Float32).alias("imb_x_clock"),
        (dev() * spread).cast(pl.Float32).alias("dev_x_spread"),
    )


FAMILIES = [
    FeatureFamily("cross", cross, n_cols=5, desc="cross-sectional ranks at one instant"),
    FeatureFamily("agg", aggregate, n_cols=6, desc="position inside the stage group"),
    FeatureFamily("change", change, n_cols=3, desc="30s change, stage-safe"),
    FeatureFamily("reveal", reveal, n_cols=5, desc="lagged revealed targets"),
    FeatureFamily("smooth", smooth, n_cols=10, desc="trailing 60s mean/std + residuals"),
    FeatureFamily("xs", cross_section, n_cols=4, desc="market aggregates + dispersion"),
    FeatureFamily("interact", interact, n_cols=6, desc="products with depth/size/clock"),
]
