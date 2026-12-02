"""Regression tests for the M1 (Event Discovery) speed-up.

Each optimised helper is checked against a verbatim copy of the previous
pandas / loop implementation, and the parallel per-feature loop against the
sequential one (``fork`` and ``spawn``).
"""
from __future__ import annotations

import multiprocessing as mp
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import forgedge.parallel as par
from forgedge import DiscoveryConfig, EventDiscovery
from forgedge.episodes import episode_starts
from forgedge.event_discovery import discovery as ed_mod
from forgedge.event_discovery.consistency_gate import ConsistencyGate
from forgedge.event_discovery.event_generator import (
    DIST_QUANTILES_HIGH,
    DIST_QUANTILES_LOW,
    EventGenerator,
    _apply_crossing,
    _apply_threshold,
)
from forgedge.event_discovery.models import GateParams


# ── reference (pre-optimisation) implementations ─────────────────────────

def _ref_threshold(series, threshold, direction):
    if direction == "below":
        return (series < threshold).astype(float).where(series.notna(), other=float("nan"))
    return (series > threshold).astype(float).where(series.notna(), other=float("nan"))


def _ref_crossing(series, threshold, direction):
    if direction == "below":
        current = series < threshold
        previous = series.shift(1) >= threshold
    else:
        current = series > threshold
        previous = series.shift(1) <= threshold
    cross = (current & previous).astype(float)
    cross[series.isna() | series.shift(1).isna()] = float("nan")
    return cross


def _ref_episode_starts(active, gap=1):
    active = np.asarray(active).astype(bool)
    if active.size == 0:
        return active
    bridged = active.copy()
    if gap > 0:
        idx = np.flatnonzero(active)
        if idx.size > 1:
            ends, starts = idx[:-1], idx[1:]
            hole = starts - ends - 1
            fill = (hole > 0) & (hole <= gap)
            for e, s in zip(ends[fill], starts[fill]):
                bridged[e + 1: s] = True
    prev = np.empty_like(bridged)
    prev[0] = False
    prev[1:] = bridged[:-1]
    return bridged & ~prev & active


def _ref_zero_months(series, timestamps):
    if isinstance(series.index, pd.DatetimeIndex):
        periods = series.index.to_period("M")
    else:
        periods = pd.DatetimeIndex(timestamps.values).to_period("M")
    active_vals = series.fillna(0).values.astype(bool)
    counts = pd.Series(active_vals, index=periods).groupby(level=0).sum()
    p_min, p_max = periods.min(), periods.max()
    if pd.isnull(p_min) or pd.isnull(p_max):
        return 0
    counts = counts.reindex(pd.period_range(p_min, p_max, freq="M"), fill_value=0)
    return int((counts == 0).sum())


def _series(rng, n, nan_frac=0.05, index=None, name="x_pctrank_20"):
    v = rng.normal(size=n)
    v[rng.random(n) < nan_frac] = np.nan
    return pd.Series(v, index=index, name=name)


# ── helpers ──────────────────────────────────────────────────────────────

class TestHelpers:
    @pytest.mark.parametrize("direction", ["below", "above"])
    def test_threshold_and_crossing(self, direction):
        rng = np.random.default_rng(0)
        for k in range(30):
            idx = pd.date_range("2022-01-01", periods=500, freq="1h") if k % 2 else None
            s = _series(rng, 500, nan_frac=0.1 * (k % 3), index=idx)
            thr = float(np.nanquantile(s, rng.uniform(0.05, 0.95)))
            for fn, ref in ((_apply_threshold, _ref_threshold), (_apply_crossing, _ref_crossing)):
                got, exp = fn(s, thr, direction), ref(s, thr, direction)
                pd.testing.assert_series_equal(got, exp, check_exact=True)

    def test_quantile_thresholds(self):
        rng = np.random.default_rng(1)
        gen = EventGenerator()
        for _ in range(30):
            s = _series(rng, int(rng.integers(20, 3000))).dropna()
            got = gen._compute_thresholds(s, is_zscore=False)
            exp = [float(s.quantile(q)) for q in list(DIST_QUANTILES_LOW) + list(DIST_QUANTILES_HIGH)]
            assert [t[0] for t in got] == exp

    @pytest.mark.parametrize("gap", [-1, 0, 1, 2, 5])
    def test_episode_starts(self, gap):
        rng = np.random.default_rng(2)
        for p in rng.uniform(0.0, 0.7, 60):
            a = rng.random(int(rng.integers(1, 2000))) < p
            np.testing.assert_array_equal(episode_starts(a, gap), _ref_episode_starts(a, gap))
        assert episode_starts(np.array([], dtype=bool), gap).size == 0

    def test_gate_activation_from_series(self):
        rng = np.random.default_rng(3)
        n = 3000
        ts = pd.Series(pd.date_range("2022-01-01", periods=n, freq="1h"))
        mi, nm = ed_mod._build_month_index(ts)
        gate = ConsistencyGate(GateParams(min_tpm=2.0))
        for _ in range(20):
            v = np.where(rng.random(n) < 0.05, 1.0, 0.0)
            v[rng.random(n) < 0.05] = np.nan
            s = pd.Series(v)
            active = s.fillna(0).values.astype(bool)
            from forgedge.event_discovery.consistency_gate import _count_by_month
            exp = gate.evaluate(active, _count_by_month(active, mi, nm), nm, mi)
            assert gate.evaluate_series(s, mi, nm) == exp

    def test_zero_months(self):
        rng = np.random.default_rng(4)
        for k in range(120):
            n = int(rng.integers(50, 3000))
            start = pd.Timestamp("2020-01-01") + pd.Timedelta(days=int(rng.integers(0, 400)))
            ts = pd.Series(pd.date_range(start, periods=n, freq=rng.choice(["1h", "4h", "1D"])))
            if k % 7 == 0:
                ts.iloc[rng.integers(0, n, 3)] = pd.NaT
            v = np.where(rng.random(n) < rng.uniform(0, 0.05), 1.0, 0.0)
            v[rng.random(n) < 0.05] = np.nan
            s = pd.Series(v)
            if k % 2:
                s.index = pd.DatetimeIndex(ts.ffill().bfill())
            assert ed_mod._count_zero_months(s, ts) == _ref_zero_months(s, ts)

    def test_activation_codec_roundtrip(self):
        rng = np.random.default_rng(5)
        idx = pd.RangeIndex(1000)
        v = np.where(rng.random(1000) < 0.2, 1.0, 0.0)
        v[rng.random(1000) < 0.1] = np.nan
        s = pd.Series(v, index=idx, name="evt")
        back = ed_mod._decode_activation(ed_mod._encode_activation(s), idx)
        pd.testing.assert_series_equal(back, s, check_exact=True)
        odd = pd.Series([0.5, 1.0], name="odd")
        assert ed_mod._encode_activation(odd) is odd


# ── parallel per-feature loop ────────────────────────────────────────────

def _kpi(n=3000, seed=11):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.standard_t(4, n) * 0.006))
    s = pd.Series(close)
    d = {"open_dt": pd.date_range("2022-01-01", periods=n, freq="1h"), "open": close,
         "high": close * 1.003, "low": close * 0.997, "close": close,
         "volume": np.abs(rng.normal(1e6, 2e5, n))}
    for w in (3, 6, 12, 24, 48):
        d[f"close_ret_{w:02d}"] = s.pct_change(w).fillna(0)
        d[f"close_ema_{w:02d}"] = s.ewm(span=w, adjust=False).mean()
        d[f"close_sma_{w:02d}"] = s.rolling(w, min_periods=1).mean()
    return pd.DataFrame(d)


def _cfg(max_and):
    return DiscoveryConfig(
        timestamp_col="open_dt", max_and_components=max_and,
        gate_params=GateParams(min_tpm=2.0, max_dispersion=2.5),
    )


def _digest(cands, ed):
    return (
        [(c.event_id, c.expression, repr(c.components), repr(c.activation_stats),
          c.event_series.to_numpy().tobytes(), c.event_series.name) for c in cands],
        ed.event_distribution_report,
    )


@pytest.mark.parametrize("method", ["fork", "spawn"])
@pytest.mark.parametrize("max_and", [1, 2])
def test_event_discovery_parallel_identical(monkeypatch, method, max_and):
    if method not in mp.get_all_start_methods():
        pytest.skip(f"{method} unavailable")
    monkeypatch.setattr(ed_mod, "_MIN_COLUMNS_PER_WORKER", 1)
    monkeypatch.setattr(par, "start_method", lambda: method)
    kpi = _kpi()
    cfg = _cfg(max_and)
    e1 = EventDiscovery(kpi, cfg, n_jobs=1)
    c1 = e1.run()
    e2 = EventDiscovery(kpi, cfg, n_jobs=2)
    c2 = e2.run()
    assert len(c1) > 0
    assert _digest(c2, e2) == _digest(c1, e1)


def test_retain_raw_events_stays_sequential(monkeypatch):
    monkeypatch.setattr(ed_mod, "_MIN_COLUMNS_PER_WORKER", 1)
    calls = []
    real = par.ordered_map

    def spy(*a, **k):
        calls.append(a[2])
        return real(*a, **k)

    monkeypatch.setattr(ed_mod, "ordered_map", spy)
    e = EventDiscovery(_kpi(), replace(_cfg(1), retain_raw_events=True), n_jobs=2)
    e.run()
    assert calls == []
    assert e._raw_events
