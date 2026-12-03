"""Multi-timeframe KPI features (#310) — acceptance tests.

1. no look-ahead: truncating the data at t changes no value up to t (both modes);
2. ``censored``: a re-aggregated indicator is never visible before its bucket closes;
3. recipe round-trip: same values from fresh candles;
4. ``rolling`` == ``censored`` on the last bar of every complete bucket;
5. rejection (with the valid values) of unreachable / unsupported timeframes and of a lone ``M``;
6. default ``None``: KPI table unchanged.
Plus: exact ``rolling`` vs brute force, completeness warnings, FeatureGenerator
same-timeframe derivations, month unit in the resolver.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from forgedge import build_features
from forgedge.kpi_builder import INDICATORS, MultiTimeframeConfig, multi_timeframe_features
from forgedge.kpi_builder.multi_timeframe import (
    _bucket_bounds,
    mtf_min_history,
    normalize_timeframe,
    split_mtf_suffix,
)

# Every indicator family with an exact rolling implementation.
FULL_CFG = {
    "moving_average": {"enabled": True, "params": {"periods": [5], "columns": ["close", "volume"]}},
    "ema": {"enabled": True, "params": {"periods": [9], "columns": ["close", "high"]}},
    "volatility": {"enabled": True, "params": {"periods": [6], "columns": ["close"]}},
    "min": {"enabled": True, "params": {"periods": [4], "columns": ["low"]}},
    "max": {"enabled": True, "params": {"periods": [4], "columns": ["high"]}},
    "return": {"enabled": True, "params": {"periods": [1, 3], "columns": ["close"]}},
    "rsi": {"enabled": True, "params": {"periods": [14], "columns": ["close"]}},
    "bollinger_bands": {"enabled": True, "params": {"periods": [10], "columns": ["close"]}},
    "max_drawdown": {"enabled": True, "params": {"periods": [4], "columns": ["close"]}},
}


def _candles(n=24 * 120, seed=0, gaps=True):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01 03:00", periods=n, freq="1h")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    op = np.r_[close[0], close[:-1]]
    df = pd.DataFrame({
        "ts": ts, "open": op,
        "high": np.maximum(op, close) * (1 + np.abs(rng.normal(0, 0.003, n))),
        "low": np.minimum(op, close) * (1 - np.abs(rng.normal(0, 0.003, n))),
        "close": close, "volume": rng.uniform(10, 100, n),
    })
    if gaps:
        drop = set(rng.choice(np.arange(50, n - 50), 40, replace=False))
        drop |= set(range(24 * 30 + 5, 24 * 31 + 2))      # a missing day
        df = df.drop(index=sorted(drop)).reset_index(drop=True)
    return df


def _build(c, mtf):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_features(c, timestamp_col="ts", multi_timeframe=mtf)


def _su(df):
    return [c for c in df.columns if split_mtf_suffix(c)]


# ── 1. no look-ahead ─────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["censored", "rolling"])
def test_no_lookahead(mode):
    c = _candles()
    mtf = MultiTimeframeConfig("1H", ["4H", "1D", "1W"], mode=mode, indicators=FULL_CFG)
    full = _build(c, mtf)
    cols = _su(full)
    assert cols
    for cut in (500, 1001, 1777, len(c) - 7):
        part = _build(c.iloc[:cut], mtf)
        np.testing.assert_allclose(
            part[cols].to_numpy(), full[cols].iloc[:cut].to_numpy(),
            rtol=0, atol=1e-12, equal_nan=True,
        )


# ── 2. censored never visible before its bucket closes ───────────────────

def _brute_closed(c, tf, cfg):
    """Indicator per bucket, computed independently with pandas groupby."""
    ts = pd.DatetimeIndex(c["ts"])
    start, end = _bucket_bounds(ts, tf)
    g = c.assign(_s=start).groupby("_s", sort=True)
    agg = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "volume": g["volume"].sum(),
    })
    b_end = pd.Series(end, index=start).groupby(level=0).first()
    frame = agg.reset_index(drop=True).assign(__o=np.arange(len(agg)))
    outs = []
    for name, conf in cfg.items():
        for col in conf["params"]["columns"]:
            outs.append(INDICATORS[name](frame, conf["params"]["periods"], on=col, order_on="__o"))
    return agg, b_end.to_numpy(), pd.concat(outs, axis=1)


@pytest.mark.parametrize("tf", ["4H", "1D", "1W", "1MO"])
def test_censored_matches_last_closed_bucket(tf):
    c = _candles(n=24 * 200)
    mtf = MultiTimeframeConfig("1H", [tf], indicators=FULL_CFG)
    out = _build(c, mtf)
    agg, b_end, ind = _brute_closed(c, tf, FULL_CFG)
    close_time = pd.DatetimeIndex(c["ts"]).values + np.timedelta64(1, "h")
    for i in range(0, len(c), 37):
        closed = np.flatnonzero(b_end <= close_time[i])
        for col in ind.columns:
            got = out[f"{col}_SUC{tf}"].iloc[i]
            exp = ind[col].iloc[closed[-1]] if closed.size else np.nan
            assert (np.isnan(got) and np.isnan(exp)) or got == exp, (i, col)


def test_censored_changes_only_when_a_bucket_closes():
    c = _candles(gaps=False)
    out = _build(c, MultiTimeframeConfig("1H", ["4H"]))
    v = out["close_ema_09_SUC4H"].to_numpy()
    changed = np.flatnonzero(np.r_[False, v[1:] != v[:-1]] & ~np.isnan(v))
    hours = pd.DatetimeIndex(c["ts"]).hour.to_numpy()
    # a 4H bucket opening at 00/04/... UTC closes with the bar opening at 03/07/...
    assert set(hours[changed]) <= {3, 7, 11, 15, 19, 23}


# ── 3. recipe round-trip ─────────────────────────────────────────────────

@pytest.mark.slow
def test_recipe_round_trip():
    from forgedge import DiscoveryConfig, EventDiscovery
    from forgedge.deployment import minimal_kpi_recipe, verify_kpi_recipe
    from forgedge.event_discovery.models import GateParams

    c = _candles(n=24 * 240, gaps=False)
    mtf = MultiTimeframeConfig("1H", ["4H", "1D"])
    kpi = _build(c, mtf).drop(columns=["ts"])
    ed = EventDiscovery(kpi, DiscoveryConfig(timestamp_col="open_dt", max_and_components=1,
                                             gate_params=GateParams(min_tpm=2.0, max_dispersion=3.0)))
    cands = ed.run()
    with_mtf = [x for x in cands
                if any(split_mtf_suffix(s) for comp in x.components for s in (comp.source_cols or [comp.source_feature]))]
    assert with_mtf, "fixture must produce events on re-aggregated columns"
    candles = c.rename(columns={"ts": "open_dt"})
    for cand in with_mtf[:5]:
        recipe = minimal_kpi_recipe(cand, multi_timeframe=mtf)
        assert recipe.is_complete and recipe.multi_timeframe
        assert recipe.min_history_days
        again = type(recipe).from_json(recipe.to_json())
        check = verify_kpi_recipe(cand, again, kpi)
        rebuilt = again.rebuild(candles)
        for col in {s for comp in cand.components for s in (comp.source_cols or [comp.source_feature])}:
            if col in kpi.columns:
                np.testing.assert_allclose(rebuilt[col].to_numpy(), kpi[col].to_numpy(),
                                           rtol=0, atol=1e-12, equal_nan=True)
        assert check.matches, check


def test_recipe_unresolved_without_config():
    from forgedge.deployment import minimal_kpi_recipe
    from forgedge.event_discovery.models import EventComponent

    comp = EventComponent(source_feature="close_ema_09_SUC4H", transform="identity", transform_params={},
                          transformed_col="x", threshold=1.0, threshold_type="x", direction="below",
                          event_type="threshold", expression="x<1", source_cols=["close_ema_09_SUC4H"])

    class _C:
        components = [comp]

    assert "close_ema_09_SUC4H" in minimal_kpi_recipe(_C()).unresolved_columns
    wrong_mode = MultiTimeframeConfig("1H", ["4H"], mode="rolling")
    assert "close_ema_09_SUC4H" in minimal_kpi_recipe(_C(), multi_timeframe=wrong_mode).unresolved_columns
    ok = minimal_kpi_recipe(_C(), multi_timeframe=MultiTimeframeConfig("1H", ["4H", "1D"]))
    assert ok.is_complete
    assert ok.multi_timeframe["timeframes"] == ["4H"]
    assert ok.multi_timeframe["indicators"] == {"ema": {"enabled": True, "params": {"periods": [9], "columns": ["close"]}}}


# ── 4. rolling == censored on the closing bar ────────────────────────────

@pytest.mark.parametrize("tf", ["4H", "1D", "1W"])
def test_rolling_equals_censored_at_bucket_close(tf):
    c = _candles(gaps=False)
    cen = _build(c, MultiTimeframeConfig("1H", [tf], mode="censored", indicators=FULL_CFG))
    rol = _build(c, MultiTimeframeConfig("1H", [tf], mode="rolling", indicators=FULL_CFG))
    ts = pd.DatetimeIndex(c["ts"])
    _, end = _bucket_bounds(ts, tf)
    closing = (ts.values + np.timedelta64(1, "h")) >= end
    assert closing.sum() > 10
    for col in _su(cen):
        r = col.replace(f"_SUC{tf}", f"_SUR{tf}")
        np.testing.assert_array_equal(rol[r].to_numpy()[closing], cen[col].to_numpy()[closing])


def test_rolling_exact_against_brute_force():
    """The rolling value equals the KPI Builder indicator evaluated on
    [closed buckets..., partial bucket up to the bar]."""
    c = _candles(n=24 * 60, gaps=False)
    tf = "4H"
    rol = _build(c, MultiTimeframeConfig("1H", [tf], mode="rolling", indicators=FULL_CFG))
    ts = pd.DatetimeIndex(c["ts"])
    start, _ = _bucket_bounds(ts, tf)
    agg, _, _ = _brute_closed(c, tf, FULL_CFG)
    starts = agg.index.to_numpy()
    rng = np.random.default_rng(1)
    for i in rng.choice(np.arange(60, len(c)), 25, replace=False):
        b = int(np.searchsorted(starts, start[i]))
        rows = c.iloc[:i + 1][start[:i + 1] == start[i]]
        partial = {"open": rows["open"].iloc[0], "high": rows["high"].max(), "low": rows["low"].min(),
                   "close": rows["close"].iloc[-1], "volume": rows["volume"].sum()}
        series = pd.concat([agg.iloc[:b], pd.DataFrame([partial])], ignore_index=True)
        series["__o"] = np.arange(len(series))
        for name, conf in FULL_CFG.items():
            for col in conf["params"]["columns"]:
                exp = INDICATORS[name](series, conf["params"]["periods"], on=col, order_on="__o").iloc[-1]
                for k, v in exp.items():
                    got = rol[f"{k}_SUR{tf}"].iloc[i]
                    assert (np.isnan(v) and np.isnan(got)) or abs(got - v) <= 1.01e-5, (i, k, got, v)


# ── 5. rejections ─────────────────────────────────────────────────────────

def test_rejections_list_valid_values():
    with pytest.raises(ValueError, match="Valid: .*'4H'"):
        MultiTimeframeConfig("1H", ["3H"])
    with pytest.raises(ValueError, match="Valid base timeframes"):
        MultiTimeframeConfig("3H", ["1D"])
    with pytest.raises(ValueError, match="1MO"):
        MultiTimeframeConfig("1H", ["1M"])
    with pytest.raises(ValueError, match="not reachable"):
        MultiTimeframeConfig("1D", ["4H"])                  # lower than the base
    with pytest.raises(ValueError, match="rolling"):
        MultiTimeframeConfig("1H", ["4H"], mode="rolling",
                             indicators={"atr": {"enabled": True, "params": {"periods": [14], "columns": ["close"]}}})


def test_resolver_month_unit():
    from forgedge.resolver import timeframe_minutes
    assert timeframe_minutes("1MO") == 43200
    with pytest.raises(ValueError, match="1MO"):
        timeframe_minutes("1M")
    assert normalize_timeframe("4h") == "4H" and normalize_timeframe("1mo") == "1MO"


# ── 6. default None: unchanged ───────────────────────────────────────────

def test_default_none_unchanged():
    c = _candles()
    a = build_features(c, timestamp_col="ts")
    b = build_features(c, timestamp_col="ts", multi_timeframe=None)
    pd.testing.assert_frame_equal(a, b)
    assert not _su(a)


def test_config_block_equivalent_to_argument():
    c = _candles(n=24 * 30, gaps=False)
    from forgedge.kpi_builder import DEFAULT_CONFIG
    mtf = MultiTimeframeConfig("1H", ["4H"])
    a = _build(c, mtf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = build_features(c, {**DEFAULT_CONFIG, "multi_timeframe": mtf.to_dict()}, timestamp_col="ts")
    pd.testing.assert_frame_equal(a, b)


# ── buckets, warnings, history ───────────────────────────────────────────

def test_bucket_anchors():
    ts = pd.DatetimeIndex(["2024-03-06 13:00", "2024-03-31 23:00", "2024-04-01 00:00"])  # Wed, Sun, Mon
    s4, e4 = _bucket_bounds(ts, "4H")
    assert pd.Timestamp(s4[0]) == pd.Timestamp("2024-03-06 12:00") and pd.Timestamp(e4[0]) == pd.Timestamp("2024-03-06 16:00")
    sw, ew = _bucket_bounds(ts, "1W")
    assert pd.Timestamp(sw[0]) == pd.Timestamp("2024-03-04") and pd.Timestamp(sw[1]) == pd.Timestamp("2024-03-25")
    assert pd.Timestamp(sw[2]) == pd.Timestamp("2024-04-01")
    sm, em = _bucket_bounds(ts, "1MO")
    assert pd.Timestamp(sm[1]) == pd.Timestamp("2024-03-01") and pd.Timestamp(em[1]) == pd.Timestamp("2024-04-01")


def test_tz_aware_input_converted_to_utc():
    c = _candles(n=24 * 20, gaps=False)
    a = _build(c, MultiTimeframeConfig("1H", ["1D"]))
    c2 = c.assign(ts=pd.DatetimeIndex(c["ts"]).tz_localize("UTC").tz_convert("Europe/Rome"))
    b = _build(c2, MultiTimeframeConfig("1H", ["1D"]))
    np.testing.assert_allclose(a[_su(a)].to_numpy(), b[_su(b)].to_numpy(), equal_nan=True, rtol=0, atol=0)


def test_incomplete_bucket_warning():
    c = _candles()
    with pytest.warns(UserWarning, match="incomplete bucket"):
        build_features(c, timestamp_col="ts", multi_timeframe=MultiTimeframeConfig("1H", ["1D"]))


def test_min_history():
    h = mtf_min_history(MultiTimeframeConfig("1H", ["1W"], indicators={
        "ema": {"enabled": True, "params": {"periods": [200], "columns": ["close"]}}}))
    assert h["1W"] == 1400.0  # 200 weeks


# ── FeatureGenerator: same-timeframe derivations only ────────────────────

def test_feature_generator_same_timeframe_only():
    from forgedge.event_discovery.classifier import TypeClassifier
    from forgedge.event_discovery.feature_generator import FeatureGenerator
    from forgedge.event_discovery.models import EventComponent, build_feature_series

    c = _candles(n=24 * 60, gaps=False)
    kpi = _build(c, MultiTimeframeConfig("1H", ["4H", "1D"])).drop(columns=["ts"])
    ext, meta = FeatureGenerator().generate(kpi, TypeClassifier().fit(kpi))
    # ``_xtf`` names are the cross-timeframe pairs of #311 (tests/test_cross_timeframe.py).
    derived = [m for m in meta if m not in kpi.columns and split_mtf_suffix(m) and "_xtf_" not in m]
    assert "ratio_close_ema09_ema96_SUC4H" in derived
    assert "ratio_close_ema09_ema96_SUC1D" in derived
    for name in derived:
        tfs = {split_mtf_suffix(s)[2] if split_mtf_suffix(s) else "base" for s in meta[name].source_cols}
        assert len(tfs) == 1 and "base" not in tfs, (name, meta[name].source_cols)
        assert name.endswith(split_mtf_suffix(meta[name].source_cols[0])[2])
    # out-of-sample replay rebuilds the same series from the KPI columns
    name = "ratio_close_ema09_ema96_SUC4H"
    comp = EventComponent(source_feature=name, transform="identity", transform_params={},
                          transformed_col=name, threshold=1.0, threshold_type="x", direction="below",
                          event_type="threshold", expression="x", source_cols=meta[name].source_cols)
    pd.testing.assert_series_equal(build_feature_series(comp, kpi), ext[name], check_names=False)
