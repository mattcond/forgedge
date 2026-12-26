"""Per-bar candlestick *geometry* features (continuous, scale-free).

Instead of pre-baking named patterns (``is_hammer`` …) with hardcoded human
thresholds — which works against FORGE deriving its own distributional
thresholds — this exposes the raw geometric primitives of each candle as
continuous, scale-free measures.  FORGE's Event Discovery can then discover
pattern-like conditions itself with asset-adaptive thresholds, e.g. a bullish
hammer becomes ``lower_wick > p90 AND close_pos > p80``.

Features (all in ``[-1, 1]`` or ``[0, 1]``, invariant to a global price scale):

==============  ===========================================  ===============
column          formula                                       meaning
==============  ===========================================  ===============
``body``        ``(close - open) / (high - low)``             signed body size
``upper_wick``  ``(high - max(open, close)) / (high - low)``  upper shadow
``lower_wick``  ``(min(open, close) - low) / (high - low)``   lower shadow
``close_pos``   ``(close - low) / (high - low)``              close in range
``range_pct``   ``(high - low) / close``                      bar amplitude
``gap``         ``(open - prev_close) / prev_close``          opening gap
==============  ===========================================  ===============

By construction ``abs(body) + upper_wick + lower_wick == 1`` on non-flat bars.

``body_abs`` (``|body|``) is a seventh, opt-in column: :func:`candle_features`
does not add it, ``build_features()`` computes it when an indicator of its
config reads it (#336).  A moving average of the signed ``body`` cancels green
against red candles; one of ``body_abs`` measures how large bodies are.
"""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_OHLC = ("open", "high", "low", "close")

#: Columns added by :func:`candle_features`.
GEOMETRY_COLUMNS = ("body", "upper_wick", "lower_wick", "close_pos", "range_pct", "gap")
#: Geometry columns an indicator of the ``build_features`` config may read.
INDICATOR_GEOMETRY_COLUMNS = GEOMETRY_COLUMNS + ("body_abs",)


def candle_features(
    df: pd.DataFrame,
    *,
    order_on: str = "open_dt",
    add_gap: bool = True,
    round_to: int = 5,
) -> pd.DataFrame:
    """Add per-bar candlestick geometry features to ``df``.

    Parameters
    ----------
    df : pd.DataFrame
        A frame with ``open``/``high``/``low``/``close`` (e.g. the output of
        :func:`~forgedge.kpi_builder.builder.build_features`).
    order_on : str
        Column used to order the series before computing ``gap`` (default
        ``open_dt``).  Falls back to a ``DatetimeIndex``; otherwise assumes the
        existing row order is chronological.
    add_gap : bool
        Compute the opening ``gap`` vs the previous bar's close (needs ordering).
    round_to : int
        Decimal places for the produced columns.

    Returns
    -------
    pd.DataFrame
        A copy of ``df`` with the geometry columns appended.  Flat bars
        (``high == low``) yield ``NaN`` for the ratio features rather than
        dividing by zero.
    """
    missing = [c for c in _OHLC if c not in df.columns]
    if missing:
        raise KeyError(
            f"candle_features richiede le colonne {list(_OHLC)}; mancano: {missing}"
        )

    names = GEOMETRY_COLUMNS if add_gap else tuple(c for c in GEOMETRY_COLUMNS if c != "gap")
    out = df.copy()
    for name, values in candle_geometry(out, names, order_on=order_on, round_to=round_to).items():
        out[name] = values
    return out


def candle_geometry(
    df: pd.DataFrame,
    names: Sequence[str],
    *,
    order_on: str = "open_dt",
    round_to: int = 5,
) -> "dict[str, pd.Series]":
    """The requested geometry columns, index-aligned to ``df``.

    ``names`` may hold any of :data:`GEOMETRY_COLUMNS` plus ``body_abs``
    (``|body|``, #336), which :func:`candle_features` does not add.
    ``df`` must have ``open``/``high``/``low``/``close``.
    """
    o, h, l, c = (df[col].astype(float) for col in _OHLC)
    rng = h - l

    def _sdiv(num: pd.Series, den: pd.Series) -> pd.Series:
        """Safe divide: ±inf (division by a zero range) → NaN."""
        return (num / den).replace([np.inf, -np.inf], np.nan)

    def _gap() -> pd.Series:
        if order_on in df.columns:
            base = df.sort_values(order_on)
        elif isinstance(df.index, pd.DatetimeIndex):
            base = df.sort_index()
        else:
            logger.debug("candle_features: '%s' assente e nessun DatetimeIndex; assumo già ordinato", order_on)
            base = df
        prev_close = base["close"].astype(float).shift(1)
        # index-aligned back to `df` on assignment
        return _sdiv(base["open"].astype(float) - prev_close, prev_close)

    formulas = {
        "body": lambda: _sdiv(c - o, rng),
        "upper_wick": lambda: _sdiv(h - np.maximum(o, c), rng),
        "lower_wick": lambda: _sdiv(np.minimum(o, c) - l, rng),
        "close_pos": lambda: _sdiv(c - l, rng),
        "range_pct": lambda: _sdiv(rng, c),
        "gap": _gap,
        "body_abs": lambda: _sdiv((c - o).abs(), rng),
    }
    return {name: formulas[name]().round(round_to) for name in names}
