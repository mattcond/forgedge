"""Regression tests for the Rule Discovery (M3) speed-up.

* the vectorised take-profit scan vs the former per-trade loop;
* memoised backtest intermediates (window, fills, episode labels shared on
  ``_PreparedCandles`` across grid cells) vs a fresh preparation per call;
* ``RuleDiscovery`` never mutating the caller's frame (shallow copy under
  Copy-on-Write), and still sorting an unsorted one.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from forgedge.rule_discovery import backtest as bt
from forgedge.rule_discovery.models import BacktestParams


def _ref_scan_exit(fill_rn, target_rn, sell_price, hit_arr, target_arr, valid, is_short, params):
    size = fill_rn.size
    exit_price = np.full(size, np.nan)
    exit_rn = np.full(size, -1, dtype=np.int64)
    target_hit = np.zeros(size, dtype=bool)
    idx = np.where(valid)[0]
    exit_price[idx] = target_arr[target_rn[idx]]
    exit_rn[idx] = target_rn[idx]
    if not params.early_stopping:
        return exit_price, exit_rn, target_hit
    for i in idx:
        frn, trn, sp = int(fill_rn[i]), int(target_rn[i]), sell_price[i]
        lo, hi = frn + 1, trn + 1
        if lo >= hi:
            continue
        window = hit_arr[lo:hi]
        mask = (window <= sp) if is_short else (window >= sp)
        if mask.any():
            exit_price[i] = sp
            exit_rn[i] = lo + int(np.argmax(mask))
            target_hit[i] = True
    return exit_price, exit_rn, target_hit


@pytest.mark.parametrize("is_short", [False, True])
@pytest.mark.parametrize("h", [0, 1, 3, 17])
@pytest.mark.parametrize("early", [True, False])
def test_scan_exit_matches_loop(monkeypatch, is_short, h, early):
    rng = np.random.default_rng(h + 10 * is_short)
    n = 600
    hit_arr = 100 + np.cumsum(rng.normal(0, 1, n))
    hit_arr[rng.random(n) < 0.03] = np.nan
    target_arr = hit_arr + rng.normal(0, 0.5, n)
    m = 120
    fill_rn = np.sort(rng.integers(-1, n - 1, m))
    valid_fill = fill_rn >= 0
    target_rn = np.where(valid_fill, fill_rn + h, -1)
    valid = valid_fill & (target_rn < n)
    sell = rng.uniform(95, 110, m)
    p = BacktestParams(target_h=h, early_stopping=early)
    # tiny chunks exercise the chunked path too
    for cells in (4_000_000, max(h, 1) * 7):
        monkeypatch.setattr(bt, "_EXIT_SCAN_CELLS", cells)
        got = bt._scan_exit(fill_rn, target_rn, sell, hit_arr, target_arr, valid, is_short, p)
        exp = _ref_scan_exit(fill_rn, target_rn, sell, hit_arr, target_arr, valid, is_short, p)
        for g, e in zip(got, exp):
            np.testing.assert_array_equal(g, e)


def _candles(n=900, seed=3):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    df = pd.DataFrame({
        "open_dt": pd.date_range("2022-01-01", periods=n, freq="1D"),
        "open": close * (1 + rng.normal(0, 0.002, n)),
        "high": close * (1 + np.abs(rng.normal(0, 0.01, n))),
        "low": close * (1 - np.abs(rng.normal(0, 0.01, n))),
        "close": close,
    })
    sig = (rng.random(n) < 0.08).astype(float)
    for s in rng.integers(0, n - 5, 15):
        sig[s:s + 3] = 1.0
    df["sig"] = sig
    return df


def test_memoised_backtest_matches_fresh_preparation():
    df = _candles()
    shared = bt._PreparedCandles(df, "sig", "open_dt")
    combos = itertools.product(
        ("long", "short"), ("market", "limit"), (0.0, 0.01), (0.01, 0.04),
        (0, 2, 9), (0, 3), (True, False),
    )
    windows = ((None, None), ("2022-06-01", "2023-06-01"), ("2023-02-15", None))
    n = 0
    for direction, buy, drop, sell, th, delay, es in combos:
        p = BacktestParams(direction=direction, buy_type=buy, buy_drop_pct=drop,
                           sell_pct=sell, target_h=th, buy_delay_bar=delay, early_stopping=es)
        for tf, tt in windows:
            a, ta = bt.run_backtest(df, "sig", p, tf, tt, return_trades=True)  # fresh prep
            b, tb = bt.run_backtest(df, "sig", p, tf, tt, return_trades=True, _prepared=shared)
            assert repr(a) == repr(b)
            pd.testing.assert_frame_equal(ta, tb)
            n += 1
    assert n > 500
    assert shared._memo  # intermediates were reused


def test_memoised_arrays_are_read_only():
    df = _candles()
    prep = bt._PreparedCandles(df, "sig", "open_dt")
    bt.run_backtest(df, "sig", BacktestParams(), _prepared=prep)
    for v in prep._memo.values():
        arrays = [v] if isinstance(v, np.ndarray) else (
            [v.signal_rn, v.months] if isinstance(v, bt._Window) else list(v))
        for a in arrays:
            assert not a.flags.writeable


@pytest.mark.slow
def test_rule_discovery_leaves_caller_frame_untouched():
    from forgedge import AlphaConfig, AlphaDiscovery, DiscoveryConfig, EventDiscovery
    from forgedge.rule_discovery.discovery import RuleDiscovery
    from test_forge import _FAST_RD_CONFIG, _ohlc_kpi_table

    ed = EventDiscovery(_ohlc_kpi_table(), DiscoveryConfig(max_and_components=1))
    cands = ed.run()
    ad = AlphaDiscovery(ed.df, cands, AlphaConfig(asset="T", timeframe="4H"))
    ad.run()
    by_id = {c.event_id: c for c in cands}
    frame = ed.df
    cols = list(frame.columns)
    digest = pd.util.hash_pandas_object(frame, index=True).sum()
    promoted = ad.promoted_contracts()[:5]
    assert promoted
    for c in promoted:
        RuleDiscovery(frame, c, by_id[c.event_candidate_id], config=_FAST_RD_CONFIG).run()
    assert list(frame.columns) == cols
    assert pd.util.hash_pandas_object(frame, index=True).sum() == digest


def test_prepare_frame_sorts_unsorted_index():
    from forgedge.rule_discovery.discovery import RuleDiscovery

    df = _candles(n=50).set_index("open_dt")
    shuffled = df.sample(frac=1.0, random_state=0)
    rd = RuleDiscovery.__new__(RuleDiscovery)
    from forgedge.rule_discovery.models import RuleDiscoveryConfig
    rd.config = RuleDiscoveryConfig()
    out = rd._prepare_frame(shuffled)
    assert out.index.is_monotonic_increasing
    pd.testing.assert_frame_equal(out[list(df.columns)], df, check_column_type=False)
    assert list(shuffled.columns) == list(df.columns)  # caller frame not extended
