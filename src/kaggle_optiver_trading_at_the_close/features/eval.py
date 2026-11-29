"""Correlation operators for scoring a single feature against the target."""

import polars as pl


def ic(x: pl.Series, y: pl.Series, *, rank: bool = True) -> float:
    """Correlation between two equal-length columns; rank IC by default.

    Pairs where either side is null, NaN or infinite are dropped (ratios over
    missing book levels produce them, and one ``inf`` turns the whole result into
    NaN). Returns ``nan`` when fewer than two usable pairs are left or a column is
    constant.
    """
    xy = pl.DataFrame({"x": x, "y": y}).drop_nulls()
    finite = [
        pl.col(c).is_finite() for c, dtype in xy.schema.items() if dtype.is_float()
    ]
    if finite:
        xy = xy.filter(pl.all_horizontal(finite))
    if len(xy) < 2:
        return float("nan")

    method = "spearman" if rank else "pearson"
    value = xy.select(pl.corr("x", "y", method=method)).item()
    return float("nan") if value is None else float(value)
