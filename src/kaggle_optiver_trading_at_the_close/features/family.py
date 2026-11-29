"""Feature families: one function per family, ``df -> df``.

A family function receives the frame carrying the raw columns plus every upstream
family's output, and returns new columns under short names. ``build`` prefixes them,
so a family cannot desync its column names from its family name (and the model's
input set stays exactly "everything a family returned").

Returned column names are either:

* short names -> prefixed to ``f__<family>__<col>``, become model features;
* ``tmp_*``   -> kept as-is, shared scratch for later families, never fed to a model.

The rules ``build`` does *not* police live in ``tests/test_features.py``: row count
and duplicate names are already raised by ``DataFrame.hstack``, and ``n_cols`` /
dtypes are asserted there on a real frame.

Polars, not pandas: the A/B loop is what pays the bill (5.2M rows x N families, run
dozens of times), and every family must stay on one container -- converting
mid-pipeline copies the whole frame. If a family genuinely needs the pandas rolling
API, convert locally inside it and accept the copy.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import polars as pl

Frame = pl.DataFrame
FeatureFn = Callable[[Frame], Frame]

FEATURE_PREFIX = "f__"
TEMP_PREFIX = "tmp_"


@dataclass(frozen=True)
class FeatureFamily:
    """One feature family.

    ``n_cols`` is how many columns ``fn`` returns (scratch included); it lets you size
    a feature budget before computing anything, and the test suite checks it against
    reality so a family cannot quietly grow.
    """

    name: str
    fn: FeatureFn
    n_cols: int
    desc: str = ""


def build_frame(
    df: Frame,
    families: Sequence[FeatureFamily],
) -> Frame:
    """Append every family's columns to ``df`` and return the result."""
    out = df
    for fam in families:
        new = fam.fn(out)
        out = out.hstack(
            new.rename(
                {
                    col: f"{FEATURE_PREFIX}{fam.name}__{col}"
                    for col in new.columns
                    if not col.startswith(TEMP_PREFIX)
                }
            )
        )
    return out


def feature_columns(df: Frame) -> list[str]:
    """Feature columns of ``df``, in frame order -- exactly what the model may see."""
    return [c for c in df.columns if c.startswith(FEATURE_PREFIX)]
