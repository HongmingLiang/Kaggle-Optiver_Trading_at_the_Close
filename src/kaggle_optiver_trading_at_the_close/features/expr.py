"""Row-wise column expressions shared by the families.

A family that needs ``dev``, ``rel_imb`` or the stage key rebuilds it here instead of
reading a scratch column left behind by another family. Two reasons:

* every builder below reads **raw** columns only -- no windows, no aggregation -- so
  recomputing one costs microseconds against the rolling/grouped work that dominates
  a build;
* a shared scratch column would make ``build_frame`` order-dependent (a family could
  only run after its producer) and would put non-features into the frame, where they
  have to be special-cased out of the model input.

Price quantities are in bps against ``wap``, following ``docs/eda-findings.md``.
"""

import polars as pl
from polars import Expr, col

BPS = 1e4


def div(num: Expr, den: Expr) -> Expr:
    """``num / den`` with null instead of inf when ``den`` is zero."""
    return num / pl.when(den == 0).then(None).otherwise(den)


def mid_price() -> Expr:
    """Level-1 mid."""
    return (col("bid_price") + col("ask_price")) / 2


def dev() -> Expr:
    """Reference price minus VWAP, in bps."""
    return (col("reference_price") - col("wap")) / col("wap") * BPS


def rel_imb() -> Expr:
    """Signed unmatched volume over matched volume."""
    return div(
        col("imbalance_size") * col("imbalance_buy_sell_flag"),
        col("matched_size"),
    )


def book_imb() -> Expr:
    """Level-1 depth imbalance in ``[-1, 1]``."""
    return div(
        col("bid_size") - col("ask_size"),
        col("bid_size") + col("ask_size"),
    )


def rel_spread() -> Expr:
    """Bid-ask spread over VWAP -- dimensionless, so it is comparable across stocks."""
    return div(col("ask_price") - col("bid_price"), col("wap"))


def mid_dev() -> Expr:
    """Traded VWAP above the size-weighted mid.

    Equal to ``book_imb * rel_spread / 2`` up to the VWAP-vs-mid gap. Strongest single
    feature of the set: the one interaction a tree cannot build from two splits.
    """
    return div(col("wap") - mid_price(), col("wap"))


def stage_key() -> Expr:
    """0 / 1 / 2 for the three auction stages.

    The breakpoints are 290/300 and 470/480, not 300/480: ``sib`` jumps by 10 there
    while the data source changes, so a window must never span them
    (``docs/eda-findings.md`` §1).
    """
    sib = col("seconds_in_bucket")
    return (sib >= 300).cast(pl.Int8) + (sib >= 480).cast(pl.Int8)
