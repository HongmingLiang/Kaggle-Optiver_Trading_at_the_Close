"""Basic row-wise factors over one closing-auction snapshot.

Ported from PKUAFT/AFT-2025-Competition-Reproduction-Training
(``Feature Engineer/Factor/Factor/Factor.py``), keeping only the snapshot-level
families and fixing what does not survive the transfer:

* that library mutates the frame in place and returns it; here every family is a
  pure ``df -> df`` returning new columns (see :mod:`.families`);
* its ``auction_fusion_factors`` needs ``auc_bid_size`` / ``auc_ask_size``, auction
  book columns this competition does not ship;
* ratios whose denominator is a raw size (``price_to_depth_bid``, ``kyle_lambda``)
  are scale-dependent per stock and were dropped or renormalised by ``wap``;
* pairs that are affine transforms of each other were collapsed to one column
  (``execution_pressure`` / ``non_execution_risk``, ``l1_bid_ask_size_ratio`` /
  ``l1_bid_ask_size_imbalance``).

Three more collapses are this competition's arithmetic, measured on real data (all
three pairs rank-correlate at 1.0000): ``notional_imb`` ~ ``book_imb``, because prices
are quoted relative to ``wap`` and stay within a few bps of 1; ``wap_pos`` ~
``bid_size / (bid_size + ask_size)``, because ``wap`` is the size-weighted mid; and
``signed_share`` ~ ``rel_imb`` once the flag fixes the sign. ``mid_dev`` survives as
the one non-collinear interaction -- it equals ``book_imb * rel_spread / 2`` up to the
gap between traded VWAP and size-weighted mid -- and it carries the strongest
single-feature IC of the set.

Every factor here is row-wise, so it is causal by construction and costs nothing at
prediction time. Price deviations are in bps against ``wap``, following
``docs/eda-findings.md``.
"""

from __future__ import annotations

import polars as pl

from .family import FeatureFamily, Frame

BPS = 1e4


def _div(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    """``num / den`` with null instead of inf when ``den`` is zero."""
    return num / pl.when(den == 0).then(None).otherwise(den)


def pool(df: Frame) -> Frame:
    """Auction pool: matched volume, residual imbalance and its direction."""
    matched = pl.col("matched_size")
    imb = pl.col("imbalance_size")
    total = matched + imb.abs()
    signed = imb * pl.col("imbalance_buy_sell_flag")
    book = pl.col("bid_size") + pl.col("ask_size")
    return df.select(
        _div(matched, total).cast(pl.Float32).alias("matched_share"),
        _div(signed, matched).cast(pl.Float32).alias("rel_imb"),
        _div(imb.abs(), book).cast(pl.Float32).alias("imb_over_book"),
        _div(total, book).cast(pl.Float32).alias("pool_over_book"),
    )


def book(df: Frame) -> Frame:
    """Level-1 order book: spread, depth, and the spread-scaled imbalance."""
    spread = pl.col("ask_price") - pl.col("bid_price")
    depth = pl.col("bid_size") + pl.col("ask_size")
    mid = (pl.col("bid_price") + pl.col("ask_price")) / 2
    return df.select(
        _div(spread, pl.col("wap")).cast(pl.Float32).alias("rel_spread"),
        _div(
            pl.col("bid_size") - pl.col("ask_size"), depth
        ).cast(pl.Float32).alias("book_imb"),
        # book_imb * rel_spread / 2 up to the traded-VWAP vs size-weighted-mid gap;
        # kept because it is the interaction a tree cannot build itself
        _div(pl.col("wap") - mid, pl.col("wap")).cast(pl.Float32).alias("mid_dev"),
        depth.log1p().cast(pl.Float32).alias("log_depth"),
    )


def price(df: Frame) -> Frame:
    """Deviations between the three auction prices (``null`` before 15:55)."""
    wap = pl.col("wap")
    reference = pl.col("reference_price")
    near = pl.col("near_price")
    far = pl.col("far_price")
    return df.select(
        ((reference - wap) / wap * BPS).cast(pl.Float32).alias("dev"),
        ((near - wap) / wap * BPS).cast(pl.Float32).alias("near_dev"),
        ((far - wap) / wap * BPS).cast(pl.Float32).alias("far_dev"),
        ((near - far) / wap * BPS).cast(pl.Float32).alias("near_far"),
        ((near - reference) / wap * BPS).cast(pl.Float32).alias("near_ref"),
    )


def clock(df: Frame) -> Frame:
    """Seconds into the ten-minute window: the only feature carrying time."""
    return df.select(pl.col("seconds_in_bucket").cast(pl.Float32).alias("seconds"))


FAMILIES = [
    FeatureFamily("pool", pool, n_cols=4, desc="auction pool volume and direction"),
    FeatureFamily("book", book, n_cols=4, desc="L1 spread, depth, scaled imbalance"),
    FeatureFamily("price", price, n_cols=5, desc="deviation between the three prices"),
    FeatureFamily("clock", clock, n_cols=1, desc="seconds in bucket"),
]
