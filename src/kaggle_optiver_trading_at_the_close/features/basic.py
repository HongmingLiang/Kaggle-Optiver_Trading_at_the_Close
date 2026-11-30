"""Basic row-wise factors over one closing-auction snapshot.

Ported from PKUAFT/AFT-2025-Competition-Reproduction-Training
(``Feature Engineer/Factor/Factor/Factor.py``), keeping only the snapshot-level
families and fixing what does not survive the transfer:

* that library mutates the frame in place and returns it; here every family is a
  pure ``df -> df`` returning new columns (see :mod:`.family`);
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
prediction time. The quantities later families reuse (``dev``, ``rel_imb``,
``book_imb``, ``mid_dev``, the stage key) live in :mod:`.expr` and are rebuilt from
raw columns wherever they are needed, so no family depends on another having run.
"""

from __future__ import annotations

import polars as pl

from .expr import BPS, book_imb, dev, div, mid_dev, rel_imb, rel_spread
from .family import FeatureFamily, Frame


def pool(df: Frame) -> Frame:
    """Auction pool: matched volume, residual imbalance and its direction."""
    matched = pl.col("matched_size")
    imb = pl.col("imbalance_size")
    total = matched + imb.abs()
    book = pl.col("bid_size") + pl.col("ask_size")
    return df.select(
        div(matched, total).cast(pl.Float32).alias("matched_share"),
        rel_imb().cast(pl.Float32).alias("rel_imb"),
        div(imb.abs(), book).cast(pl.Float32).alias("imb_over_book"),
        div(total, book).cast(pl.Float32).alias("pool_over_book"),
    )


def book(df: Frame) -> Frame:
    """Level-1 order book: spread, depth, and the spread-scaled imbalance."""
    return df.select(
        rel_spread().cast(pl.Float32).alias("rel_spread"),
        book_imb().cast(pl.Float32).alias("book_imb"),
        mid_dev().cast(pl.Float32).alias("mid_dev"),
        (pl.col("bid_size") + pl.col("ask_size")).log1p().cast(pl.Float32).alias("log_depth"),
    )


def price(df: Frame) -> Frame:
    """Deviations between the three auction prices (``null`` before 15:55)."""
    wap = pl.col("wap")
    reference = pl.col("reference_price")
    near = pl.col("near_price")
    far = pl.col("far_price")
    return df.select(
        dev().cast(pl.Float32).alias("dev"),
        ((near - wap) / wap * BPS).cast(pl.Float32).alias("near_dev"),
        ((far - wap) / wap * BPS).cast(pl.Float32).alias("far_dev"),
        ((near - far) / wap * BPS).cast(pl.Float32).alias("near_far"),
        ((near - reference) / wap * BPS).cast(pl.Float32).alias("near_ref"),
    )


def time(df: Frame) -> Frame:
    """Everything time-related: seconds in bucket plus the stage-3 slopes.

    ``seconds`` alone already reproduces ``seconds_in_bucket_group`` and both stage
    dummies -- splitting at 300 and 480 recovers that partition exactly -- so those
    three are *not* emitted: given ``seconds`` they carry zero information.

    What is emitted is the part a tree cannot get for free: each feature's stage-3
    slope. A tree could learn it by splitting at 480 first, but only by spending a
    depth level, and stage 3 is exactly the regime where ``rel_imb`` turns monotone
    (``docs/eda-findings.md`` §3.5).
    """
    sib = pl.col("seconds_in_bucket")
    s3 = (sib >= 480).cast(pl.Float32)
    return df.select(
        sib.cast(pl.Float32).alias("seconds"),
        (s3 * dev()).cast(pl.Float32).alias("dev_s3"),
        (s3 * rel_imb()).cast(pl.Float32).alias("rel_imb_s3"),
        (s3 * book_imb()).cast(pl.Float32).alias("book_imb_s3"),
    )


FAMILIES = [
    FeatureFamily("pool", pool, n_cols=4, desc="auction pool volume and direction"),
    FeatureFamily("book", book, n_cols=4, desc="L1 spread, depth, scaled imbalance"),
    FeatureFamily("price", price, n_cols=5, desc="deviation between the three prices"),
    FeatureFamily("time", time, n_cols=4, desc="seconds + stage-3 slopes"),
]
