"""Multi-timeframe KPI features — indicators on timeframes *above* the candles (#310).

The base candles are re-aggregated into higher-timeframe buckets and the KPI
Builder indicators are computed on those buckets, then brought back onto every
base bar with no look-ahead.  The operational timeframe (target, backtest,
regime, M2/M3) stays the base bar's.

Buckets (UTC anchors)
---------------------
* minutes / hours: the epoch grid (``floor``) — for divisors of a day this is
  midnight-aligned (``4H`` buckets open at 00/04/08/... UTC);
* ``1D``: midnight UTC; ``1W``: Monday 00:00 UTC; ``1MO``: calendar month.

A bucket aggregates its base bars as open = first open, high = max, low = min,
close = last close, volume = plain sum.  Incomplete buckets (series edges, data
gaps) are **kept**, with a ``UserWarning`` listing them when their bar count is
below ``min_bucket_completeness`` × the *typical* count (the median bucket size
observed in the data, not a calendar count — markets with sessions have fewer
bars per day than 24/7 ones).

Modes and causality — information on base bar *t* is filtered up to the close
of *t* inclusive, and nothing after
------------------------------------------------------------------------------
* ``censored`` (suffix ``_SUC<TF>``, default): bar *t* carries the indicators
  of the last bucket already **closed** at the close of *t* (a bucket is closed
  when its calendar end ≤ open(t) + base bar length — so a bucket ending with
  *t* is visible on *t*).  Values stay put until the next bucket closes.
* ``rolling`` (suffix ``_SUR<TF>``): the current bucket is **partial**, built
  from the base bars from the bucket's open up to *t* (open = bucket open,
  high/low so far, close = close of *t*, volume = sum so far); the indicator is
  evaluated on the closed buckets **plus** that partial one.  On the bar that
  closes a bucket the two modes coincide (the closed value is used directly).

  Exact for the indicators whose value at the last point can be rebuilt from
  the closed history plus that point: finite-window families (SMA, rolling
  min/max, returns, volatility, Bollinger, max-drawdown) are evaluated with the
  very KPI Builder functions on short blocks ``[closed history…, partial]``;
  the recursive ones (EMA, RSI) step the closed series' own EWM state once with
  the partial value.  Other indicators are rejected in ``rolling`` mode.

Windows stay in bars **of the aggregated timeframe** (EMA 20 on 12H = 20 bars of
12H).  Column suffix: ``_SUC<TF>`` / ``_SUR<TF>`` (``close_ema_20_SUC12H``,
``close_rsi_14_SUR1D``, ``…_SUC1MO``).
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "MultiTimeframeConfig",
    "REACHABLE_TIMEFRAMES",
    "DEFAULT_MTF_INDICATORS",
    "ROLLING_SUPPORTED",
    "normalize_timeframe",
    "multi_timeframe_features",
    "mtf_suffix",
    "split_mtf_suffix",
    "mtf_min_history",
]

#: Higher timeframes reachable from each declared base timeframe (phase 1:
#: static table — a timeframe not listed, or a base not in the table, is
#: rejected with the valid values).
REACHABLE_TIMEFRAMES: Dict[str, Tuple[str, ...]] = {
    "1m":  ("5m", "15m", "30m", "1H", "4H", "1D"),
    "5m":  ("15m", "30m", "1H", "2H", "4H", "12H", "1D"),
    "15m": ("30m", "1H", "2H", "4H", "6H", "12H", "1D", "1W"),
    "30m": ("1H", "2H", "4H", "6H", "12H", "1D", "1W"),
    "1H":  ("2H", "4H", "6H", "12H", "1D", "1W", "1MO"),
    "2H":  ("4H", "6H", "12H", "1D", "1W", "1MO"),
    "4H":  ("12H", "1D", "1W", "1MO"),
    "6H":  ("12H", "1D", "1W", "1MO"),
    "12H": ("1D", "1W", "1MO"),
    "1D":  ("1W", "1MO"),
    "1W":  ("1MO",),
}

#: Reduced default indicator set for the aggregated timeframes (#310: column
#: count multiplies with every timeframe; widen it after a real run).  Same
#: format as the ``build_features`` config.
DEFAULT_MTF_INDICATORS: Mapping = {
    "ema":             {"enabled": True, "params": {"periods": [9, 25, 96], "columns": ["close"]}},
    "rsi":             {"enabled": True, "params": {"periods": [14], "columns": ["close"]}},
    "bollinger_bands": {"enabled": True, "params": {"periods": [20], "columns": ["close"]}},
    "return":          {"enabled": True, "params": {"periods": [1, 3, 12], "columns": ["close"]}},
    "volatility":      {"enabled": True, "params": {"periods": [12], "columns": ["close"]}},
}

#: Indicators with an exact ``rolling`` implementation.
ROLLING_SUPPORTED = (
    "moving_average", "ema", "volatility", "min", "max", "return", "rsi",
    "bollinger_bands", "max_drawdown",
)

_MODES = {"censored": "C", "rolling": "R"}
_UNITS = {"m": "m", "min": "m", "h": "H", "H": "H", "d": "D", "D": "D",
          "w": "W", "W": "W", "mo": "MO", "MO": "MO", "Mo": "MO"}
_TF_RE = re.compile(r"^(\d+)\s*([a-zA-Z]+)$")
_SUFFIX_RE = re.compile(r"^(?P<stem>.+)_SU(?P<mode>[CR])(?P<tf>\d+(?:m|H|D|W|MO))$")


def normalize_timeframe(tf: str) -> str:
    """Canonical spelling (``"4h"`` → ``"4H"``, ``"1mo"`` → ``"1MO"``).

    A lone ``M`` is rejected: ``1MO`` is a month, ``1m`` a minute.
    """
    m = _TF_RE.match(str(tf).strip())
    if m is None:
        raise ValueError(f"Unrecognised timeframe {tf!r}. Expected e.g. '15m', '4H', '1D', '1W', '1MO'.")
    n, unit = int(m.group(1)), m.group(2)
    if unit == "M":
        raise ValueError(
            f"Ambiguous timeframe {tf!r}: a lone 'M' is not accepted. "
            "Use '1MO' for a calendar month or '1m' for a minute."
        )
    if unit not in _UNITS or n <= 0:
        raise ValueError(f"Unknown timeframe unit in {tf!r}. Supported: m, H, D, W, MO.")
    return f"{n}{_UNITS[unit]}"


def _tf_parts(tf: str) -> Tuple[int, str]:
    m = _TF_RE.match(tf)
    return int(m.group(1)), m.group(2)


def _tf_timedelta(tf: str) -> pd.Timedelta:
    n, unit = _tf_parts(tf)
    if unit == "MO":
        return pd.Timedelta(days=30 * n)  # nominal, for history estimates only
    return pd.Timedelta(n, unit={"m": "min", "H": "h", "D": "D", "W": "W"}[unit])


def mtf_suffix(tf: str, mode: str) -> str:
    """``_SUC<TF>`` (censored) / ``_SUR<TF>`` (rolling)."""
    return f"_SU{_MODES[mode]}{normalize_timeframe(tf)}"


def split_mtf_suffix(col: str) -> Optional[Tuple[str, str, str]]:
    """``(stem, mode, TF)`` for a multi-timeframe column name, else ``None``."""
    m = _SUFFIX_RE.match(col)
    if m is None:
        return None
    mode = "censored" if m.group("mode") == "C" else "rolling"
    return m.group("stem"), mode, m.group("tf")


@dataclass
class MultiTimeframeConfig:
    """Multi-timeframe settings for :func:`~forgedge.kpi_builder.build_features`.

    Attributes
    ----------
    base_timeframe : str
        Timeframe of the input candles, as declared by the user (the key of
        :data:`REACHABLE_TIMEFRAMES`).
    timeframes : list of str
        Higher timeframes to compute (each must be reachable from the base).
    mode : {"censored", "rolling"}
        See the module docstring.  Default ``"censored"`` (more conservative).
    min_bucket_completeness : float
        Warn about buckets whose bar count is below this fraction of the
        typical count.  Warning only — no value is dropped.  Default 0.80.
    indicators : mapping or None
        ``build_features``-style config used on every aggregated timeframe.
        ``None`` = :data:`DEFAULT_MTF_INDICATORS` (reduced set).
    """

    base_timeframe: str
    timeframes: List[str]
    mode: str = "censored"
    min_bucket_completeness: float = 0.80
    indicators: Optional[Mapping] = None

    def __post_init__(self):
        self.base_timeframe = normalize_timeframe(self.base_timeframe)
        if self.base_timeframe not in REACHABLE_TIMEFRAMES:
            raise ValueError(
                f"Base timeframe {self.base_timeframe!r} is not supported for multi-timeframe "
                f"features. Valid base timeframes: {list(REACHABLE_TIMEFRAMES)}."
            )
        if isinstance(self.timeframes, str):
            self.timeframes = [self.timeframes]
        tfs = [normalize_timeframe(t) for t in self.timeframes]
        reachable = REACHABLE_TIMEFRAMES[self.base_timeframe]
        bad = [t for t in tfs if t not in reachable]
        if bad:
            raise ValueError(
                f"Timeframe(s) {bad} not reachable from base {self.base_timeframe!r}. "
                f"Valid: {list(reachable)}."
            )
        if not tfs:
            raise ValueError("MultiTimeframeConfig.timeframes is empty.")
        self.timeframes = list(dict.fromkeys(tfs))
        if self.mode not in _MODES:
            raise ValueError(f"mode must be 'censored' or 'rolling', got {self.mode!r}.")
        if not (0.0 < float(self.min_bucket_completeness) <= 1.0):
            raise ValueError("min_bucket_completeness must be in (0, 1].")
        self.min_bucket_completeness = float(self.min_bucket_completeness)
        if self.mode == "rolling":
            bad = [n for n, c in self.indicator_config().items()
                   if _enabled(c) and n not in ROLLING_SUPPORTED]
            if bad:
                raise ValueError(
                    f"Indicator(s) {bad} have no exact 'rolling' implementation. "
                    f"Supported in rolling mode: {list(ROLLING_SUPPORTED)}; use mode='censored'."
                )

    def indicator_config(self) -> Mapping:
        return DEFAULT_MTF_INDICATORS if self.indicators is None else self.indicators

    def to_dict(self) -> dict:
        return {
            "base_timeframe": self.base_timeframe,
            "timeframes": list(self.timeframes),
            "mode": self.mode,
            "min_bucket_completeness": self.min_bucket_completeness,
            "indicators": _plain(self.indicator_config()),
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "MultiTimeframeConfig":
        return cls(
            base_timeframe=data["base_timeframe"],
            timeframes=list(data["timeframes"]),
            mode=data.get("mode", "censored"),
            min_bucket_completeness=data.get("min_bucket_completeness", 0.80),
            indicators=data.get("indicators"),
        )


def _plain(cfg: Mapping) -> dict:
    return {
        name: {"enabled": bool(conf.get("enabled", True)),
               "params": {"periods": list(conf["params"]["periods"]),
                          "columns": list(conf["params"]["columns"])}}
        for name, conf in cfg.items()
    }


def _enabled(conf) -> bool:
    return bool(conf.get("enabled", True)) if isinstance(conf, Mapping) else bool(conf)


# ---------------------------------------------------------------------------
# Buckets
# ---------------------------------------------------------------------------

def _bucket_bounds(ts: pd.DatetimeIndex, tf: str) -> Tuple[np.ndarray, np.ndarray]:
    """Per-bar bucket start and end (``datetime64[ns]``, UTC-naive)."""
    n, unit = _tf_parts(tf)
    if unit == "MO":
        months = ts.values.astype("datetime64[M]")
        start_m = (months.astype(np.int64) // n) * n
        start = start_m.astype("datetime64[M]")
        end = (start_m + n).astype("datetime64[M]")
        return start.astype("datetime64[ns]"), end.astype("datetime64[ns]")
    if unit == "W":
        day = ts.normalize()
        monday = day - pd.to_timedelta(ts.dayofweek, unit="D")
        if n != 1:
            raise ValueError("Only '1W' is supported for weekly buckets.")
        start = monday.values
        return start, start + np.timedelta64(7, "D")
    if unit == "D":
        if n != 1:
            raise ValueError("Only '1D' is supported for daily buckets.")
        start = ts.floor("D").values
        return start, start + np.timedelta64(1, "D")
    delta = _tf_timedelta(tf)
    start = ts.floor(delta).values
    return start, start + delta.to_timedelta64()


def _as_utc_naive(values) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(values)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx


def _aggregate(df: pd.DataFrame, bucket: np.ndarray, cols: Sequence[str]) -> pd.DataFrame:
    """OHLCV aggregation per contiguous bucket id (first/max/min/last/sum)."""
    g = df.groupby(bucket, sort=False)
    out = {}
    if "open" in cols:
        out["open"] = g["open"].first()
    if "high" in cols:
        out["high"] = g["high"].max()
    if "low" in cols:
        out["low"] = g["low"].min()
    if "close" in cols:
        out["close"] = g["close"].last()
    if "volume" in cols:
        out["volume"] = g["volume"].sum()
    return pd.DataFrame(out)


def _partials(df: pd.DataFrame, bucket: np.ndarray, cols: Sequence[str]) -> pd.DataFrame:
    """Per-bar partial bucket (from the bucket open up to the bar)."""
    g = df.groupby(bucket, sort=False)
    out = {}
    if "open" in cols:
        out["open"] = g["open"].transform("first")
    if "high" in cols:
        out["high"] = g["high"].cummax()
    if "low" in cols:
        out["low"] = g["low"].cummin()
    if "close" in cols:
        out["close"] = df["close"]
    if "volume" in cols:
        out["volume"] = g["volume"].cumsum()
    return pd.DataFrame(out, index=df.index)


def _warn_incomplete(counts: np.ndarray, starts: np.ndarray, tf: str, threshold: float) -> None:
    if counts.size == 0:
        return
    typical = float(np.median(counts))
    low = np.flatnonzero(counts < threshold * typical)
    if low.size == 0:
        return
    shown = ", ".join(str(pd.Timestamp(starts[i])) + f" ({int(counts[i])})" for i in low[:8])
    more = f" and {low.size - 8} more" if low.size > 8 else ""
    warnings.warn(
        f"multi-timeframe {tf}: {low.size} incomplete bucket(s) kept "
        f"(< {threshold:.0%} of the typical {typical:g} base bars, "
        f"{int(counts[low].sum())} base bars affected): {shown}{more}.",
        UserWarning,
        stacklevel=4,
    )


# ---------------------------------------------------------------------------
# Indicators on the aggregated series
# ---------------------------------------------------------------------------

def _indicator_frame(agg: pd.DataFrame, cfg: Mapping) -> pd.DataFrame:
    from .builder import INDICATORS, _EXTRA_REQUIRED_COLS, _params

    frame = agg.reset_index(drop=True).copy()
    frame["__ord"] = np.arange(len(frame))
    outs = []
    for name, conf in cfg.items():
        if not _enabled(conf):
            continue
        fn = INDICATORS.get(name)
        if fn is None:
            continue
        extra = _EXTRA_REQUIRED_COLS.get(name)
        if extra and not extra.issubset(frame.columns):
            continue
        periods, columns = _params(conf)
        for col in columns:
            if col in frame.columns:
                outs.append(fn(frame, periods, on=col, order_on="__ord"))
    if not outs:
        return pd.DataFrame(index=frame.index)
    return pd.concat(outs, axis=1)


def _lookback(name: str, period: int) -> int:
    return {
        "moving_average": period, "min": period, "max": period,
        "bollinger_bands": period, "return": period + 1,
        "volatility": period + 1, "max_drawdown": 2 * period - 1,
    }[name]


def _rolling_values(name: str, period: int, col: str, agg_col: np.ndarray,
                    b_rows: np.ndarray, partial: np.ndarray, closed_out: pd.DataFrame) -> pd.DataFrame:
    """Indicator values with the last point replaced by ``partial`` — one row
    per entry of ``b_rows`` (the bar's bucket index)."""
    from .builder import INDICATORS

    m = b_rows.size
    if name in ("ema", "rsi"):
        return _recursive_rolling(name, period, col, agg_col, b_rows, partial)
    L = _lookback(name, period)
    hist = np.full((m, L), np.nan)
    offs = np.arange(L - 1, 0, -1)                      # b-1 ... b-L+1
    for j, k in enumerate(offs):
        idx = b_rows - k
        ok = idx >= 0
        hist[ok, j] = agg_col[idx[ok]]
    hist[:, L - 1] = partial
    frame = pd.DataFrame({col: hist.ravel(), "__ord": np.arange(m * L)})
    res = INDICATORS[name](frame, [period], on=col, order_on="__ord")
    return res.iloc[L - 1::L].reset_index(drop=True)


def _recursive_rolling(name: str, period: int, col: str, agg_col: np.ndarray,
                       b_rows: np.ndarray, partial: np.ndarray) -> pd.DataFrame:
    """EMA / RSI stepped once from the closed series' own EWM state, with the
    same arithmetic as pandas' ``ewm(adjust=False)``."""
    s = pd.Series(agg_col)
    prev = b_rows - 1
    has_prev = prev >= 0
    if name == "ema":
        alpha = 2.0 / (period + 1.0)
        state = s.ewm(span=period, adjust=False).mean().to_numpy()
        out = np.where(has_prev,
                       ((1 - alpha) * state[np.maximum(prev, 0)] + alpha * partial) / ((1 - alpha) + alpha),
                       partial)
        return pd.DataFrame({f"{col.lower()}_ema_{period:02d}": np.round(out, 5)})
    alpha = 1.0 / period
    delta = s.diff()
    g = delta.where(delta > 0, 0).ewm(alpha=alpha, adjust=False).mean().to_numpy()
    lo = (-delta.where(delta < 0, 0)).ewm(alpha=alpha, adjust=False).mean().to_numpy()
    p = np.maximum(prev, 0)
    d = partial - agg_col[p]
    gain = np.where(has_prev & (d > 0), d, 0.0)
    loss = np.where(has_prev & (d < 0), -d, 0.0)
    gp = np.where(has_prev, ((1 - alpha) * g[p] + alpha * gain) / ((1 - alpha) + alpha), 0.0)
    lp = np.where(has_prev, ((1 - alpha) * lo[p] + alpha * loss) / ((1 - alpha) + alpha), 0.0)
    rs = gp / (lp + 1e-10)
    out = np.round(100 - (100 / (1 + rs)), 5)
    return pd.DataFrame({f"{col.lower()}_rsi_{period:02d}": out})


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def multi_timeframe_features(df: pd.DataFrame, mtf: MultiTimeframeConfig,
                             order_on: str = "open_dt") -> pd.DataFrame:
    """Higher-timeframe indicator columns aligned to ``df``'s rows.

    ``df`` must hold ``order_on`` (datetime, UTC or tz-aware) and the raw OHLC(V)
    columns the indicators read, in chronological order.  Returns a frame with
    the same index and one column per indicator × timeframe, suffixed
    ``_SUC<TF>`` / ``_SUR<TF>``.
    """
    if order_on not in df.columns:
        raise KeyError(f"multi_timeframe_features: column {order_on!r} not found.")
    ts = _as_utc_naive(df[order_on])
    if not ts.is_monotonic_increasing:
        raise ValueError("multi_timeframe_features: rows must be in chronological order.")
    base_len = _tf_timedelta(mtf.base_timeframe).to_timedelta64()
    close_time = ts.values + base_len
    ohlcv = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    cfg = mtf.indicator_config()
    out_cols: Dict[str, np.ndarray] = {}
    for tf in mtf.timeframes:
        start, end = _bucket_bounds(ts, tf)
        new = np.r_[True, start[1:] != start[:-1]]
        bucket = np.cumsum(new) - 1                       # contiguous bucket id per bar
        first_rows = np.flatnonzero(new)
        b_start, b_end = start[first_rows], end[first_rows]
        counts = np.diff(np.r_[first_rows, len(ts)])
        _warn_incomplete(counts, b_start, tf, mtf.min_bucket_completeness)
        agg = _aggregate(df[ohlcv].reset_index(drop=True), bucket, ohlcv)
        closed_ind = _indicator_frame(agg, cfg)
        suffix = mtf_suffix(tf, mtf.mode)

        # Censored: last bucket whose end <= close of the bar.
        last_closed = np.searchsorted(b_end, close_time, side="right") - 1
        valid = last_closed >= 0
        lc = np.maximum(last_closed, 0)

        if mtf.mode == "censored":
            for c in closed_ind.columns:
                vals = closed_ind[c].to_numpy(dtype=float)
                col = np.where(valid, vals[lc], np.nan)
                out_cols[c + suffix] = col
            continue

        # Rolling: closed value on the bar that closes its bucket, else the
        # indicator over closed buckets + the partial bucket up to the bar.
        closes_here = b_end[bucket] <= close_time
        need = np.flatnonzero(~closes_here)
        part = _partials(df[ohlcv].reset_index(drop=True), bucket, ohlcv)
        from .builder import _params
        cols_here: Dict[str, np.ndarray] = {}
        for c in closed_ind.columns:
            vals = closed_ind[c].to_numpy(dtype=float)
            cols_here[c] = np.where(closes_here, vals[bucket], np.nan)
        for name, conf in cfg.items():
            if not _enabled(conf) or name not in ROLLING_SUPPORTED:
                continue
            periods, columns = _params(conf)
            for col in columns:
                if col not in agg.columns:
                    continue
                agg_col = agg[col].to_numpy(dtype=float)
                for period in periods:
                    res = _rolling_values(name, int(period), col, agg_col, bucket[need],
                                          part[col].to_numpy(dtype=float)[need], closed_ind)
                    for c in res.columns:
                        if c in cols_here:
                            cols_here[c][need] = res[c].to_numpy(dtype=float)
        for c, v in cols_here.items():
            out_cols[c + suffix] = v
    return pd.DataFrame(out_cols, index=df.index)


def mtf_min_history(mtf: MultiTimeframeConfig) -> Dict[str, float]:
    """Days of base history needed before every configured indicator is
    defined on each timeframe (longest lookback, in aggregated bars, times
    the timeframe length).  E.g. an EMA 200 on 1W needs ~200 weeks."""
    from .builder import _params
    out = {}
    for tf in mtf.timeframes:
        longest = 0
        for name, conf in mtf.indicator_config().items():
            if not _enabled(conf):
                continue
            periods, _ = _params(conf)
            for p in periods:
                p = int(p)
                longest = max(longest, _lookback(name, p) if name in
                              ("moving_average", "min", "max", "bollinger_bands", "return",
                               "volatility", "max_drawdown") else p)
        out[tf] = round(longest * _tf_timedelta(tf) / pd.Timedelta(days=1), 2)
    return out
