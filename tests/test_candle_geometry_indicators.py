"""Indicators on candle geometry (``body``, wicks, …) and their recipe (#336)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from forgedge import (
    DiscoveryConfig,
    EventDiscovery,
    build_features,
    candle_features,
    lag_features,
)
from forgedge.deployment import KpiRecipe, minimal_kpi_recipe, verify_kpi_recipe
from forgedge.event_discovery.models import EventComponent
from forgedge.kpi_builder import INDICATORS
from forgedge.kpi_builder.candle import GEOMETRY_COLUMNS

EXCLUDED = ("atr", "cci", "willr", "stochastic", "adx", "aroon", "ad")


def _cfg(columns, indicator="moving_average", periods=(3,)):
    return {indicator: {"enabled": True, "params": {"periods": list(periods), "columns": list(columns)}}}


@pytest.fixture(scope="module")
def raw():
    rng = np.random.default_rng(0)
    n = 1200
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, n)))
    open_ = np.r_[100, close[:-1]] * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + rng.exponential(0.01, n))
    low = np.minimum(open_, close) * (1 - rng.exponential(0.01, n))
    # Bars without wicks (zero denominators) and flat bars (NaN geometry).
    high[::40], low[::55] = np.maximum(open_, close)[::40], np.minimum(open_, close)[::55]
    for a in (open_, high, low):
        a[7::301] = close[7::301]
    return pd.DataFrame({"open_dt": pd.date_range("2020", periods=n), "open": open_, "high": high,
                         "low": low, "close": close, "volume": rng.uniform(1, 9, n)})


def _build(raw, cfg, **kw):
    return build_features(raw, config=cfg, timestamp_col="open_dt", **kw)


# ── build_features ───────────────────────────────────────────────────────

def test_only_the_cited_geometry_is_added(raw):
    before = set(_build(raw, _cfg(["close"])).columns)
    assert not before & {*GEOMETRY_COLUMNS, "body_abs"}
    assert set(_build(raw, _cfg(["close", "body"])).columns) - before == {"body", "body_sma_03"}
    assert set(_build(raw, _cfg(["close", "body_abs"])).columns) - before == {
        "body_abs", "body_abs_sma_03"}


def test_same_values_as_computing_the_geometry_first(raw):
    cfg = _cfg(GEOMETRY_COLUMNS, periods=(3, 10))
    shuffled = raw.sample(frac=1, random_state=3)      # gap needs chronological order
    got = _build(shuffled, cfg)
    want = _build(candle_features(raw), cfg)
    pd.testing.assert_frame_equal(got, want[got.columns])


def test_body_abs_is_the_unsigned_body(raw):
    out = _build(raw, _cfg(["body", "body_abs"]))
    pd.testing.assert_series_equal(out["body_abs"], out["body"].abs(), check_names=False)
    assert (out["body_abs_sma_03"].dropna() >= out["body_sma_03"].dropna().abs() - 1e-4).all()


def test_candle_features_afterwards_still_works(raw):
    out = candle_features(_build(raw, _cfg(["body"])))
    assert list(out.columns).count("body") == 1
    assert "body_abs" not in out.columns
    pd.testing.assert_series_equal(out["body"], candle_features(raw)["body"])


def test_geometry_already_among_the_candles_is_kept(raw):
    mine = raw.assign(body=0.25)
    out = _build(mine, _cfg(["body"]))
    assert (out["body"] == 0.25).all() and (out["body_sma_03"].dropna() == 0.25).all()


@pytest.mark.parametrize("indicator", sorted(INDICATORS))
def test_every_indicator_on_geometry(raw, indicator, caplog):
    periods = (5, 12, 4) if indicator == "macd" else (5,)
    cfg = _cfg(["lower_wick", "gap"], indicator, periods)
    with caplog.at_level(logging.WARNING):
        out = _build(raw, cfg, add_color=False)
    new = out.drop(columns=raw.columns)
    if indicator in EXCLUDED:
        assert new.empty, "skipped, and the geometry it cited is not left behind"
        assert "geometria" in caplog.text
        return
    assert {"lower_wick", "gap"} < set(new.columns)
    assert not np.isinf(new).any().any()
    assert new.iloc[30:].notna().any().all()


def test_price_indicators_keep_their_values(raw):
    """The ±inf → NaN rule is for geometry only."""
    flat = raw.assign(volume=0.0)
    cfg = _cfg(["volume", "lower_wick"], "return")
    out = _build(flat.assign(volume=np.r_[0.0, np.ones(len(flat) - 1)]), cfg)
    assert np.isinf(out["volume_ret_03"]).any()
    assert not np.isinf(out["lower_wick_ret_03"]).any()


def test_without_ohlc_the_indicator_is_skipped_with_a_warning(caplog):
    df = pd.DataFrame({"open_dt": pd.date_range("2020", periods=9), "close": np.arange(9.0)})
    with caplog.at_level(logging.WARNING):
        out = _build(df, _cfg(["close", "body"]), add_color=False)
    assert "body" not in out and "close_sma_03" in out and "'body'" in caplog.text


# ── Recipe ───────────────────────────────────────────────────────────────

def _events(table, feature):
    events = [e for e in EventDiscovery(table.copy(), DiscoveryConfig(train_ratio=1.0)).run()
              if e.components[0].source_feature == feature]
    assert events, f"fixture must produce events on {feature}"
    return events[:3]


@pytest.mark.parametrize("feature", [
    "body_sma_03", "body_sma_03_prev_01", "body_abs_sma_03", "body_abs", "body_abs_prev_02",
    "gap_sma_03", "body"])
def test_recipe_rebuilds_from_raw_candles(raw, feature):
    cfg = _cfg(["close", "body", "body_abs", "gap"])
    table = lag_features(_build(raw, cfg), "body_sma_03", "body_abs", periods=[1, 2])
    for event in _events(table, feature):
        recipe = KpiRecipe.from_json(minimal_kpi_recipe(event, cfg).to_json())
        assert recipe.is_complete and recipe.extra_columns == []
        rebuilt = recipe.rebuild(raw)
        np.testing.assert_array_equal(
            event.apply(rebuilt).fillna(0).to_numpy(), event.apply(table).fillna(0).to_numpy())
        assert verify_kpi_recipe(event, recipe, table).matches


def test_verification_does_not_reuse_the_tables_geometry(raw):
    """A geometry column the caller altered must show up as a mismatch: the
    recipe recomputes it from OHLC, as it will on fresh candles."""
    cfg = _cfg(["body"])
    table = _build(raw.assign(body=candle_features(raw)["body"].to_numpy()[::-1]), cfg)
    event = _events(table, "body_sma_03")[0]
    assert not verify_kpi_recipe(event, minimal_kpi_recipe(event, cfg), table).matches


def _candidate(feature):
    comp = EventComponent(source_feature=feature, transform="identity", transform_params={},
                          transformed_col=feature, threshold=0.0, threshold_type="x",
                          direction="above", event_type="threshold", expression=f"{feature} > 0",
                          source_cols=[feature])
    return type("Candidate", (), {"components": [comp]})()


def test_excluded_indicator_on_geometry_is_unresolved():
    recipe = minimal_kpi_recipe(_candidate("body_willr_05"), _cfg(["body"], "willr", (5,)))
    assert not recipe.is_complete and recipe.unresolved_columns == ["body_willr_05"]


def test_extra_raw_columns_are_declared_and_required(raw):
    cfg = _cfg(["close", "funding"])
    recipe = minimal_kpi_recipe(_candidate("funding_sma_03"), cfg)
    assert recipe.is_complete and recipe.extra_columns == ["funding"]
    assert "funding_sma_03" in recipe.rebuild(raw.assign(funding=1.0))
    with pytest.raises(KeyError, match="funding"):
        recipe.rebuild(raw)
    declared = minimal_kpi_recipe(
        _candidate("funding_sma_03"), cfg, base_cols=("open_dt", "close", "funding"))
    assert declared.extra_columns == []


def test_recipes_exported_before_336_still_load(raw):
    cfg = _cfg(["close", "body"])
    data = minimal_kpi_recipe(_candidate("close_sma_03"), cfg).to_dict()
    for key in ("body_abs", "extra_columns"):
        data.pop(key)
    old = KpiRecipe.from_dict(data)
    pd.testing.assert_series_equal(
        old.rebuild(raw)["close_sma_03"], _build(raw, cfg)["close_sma_03"])
    # An old "complete" recipe on geometry: used to raise on raw candles.
    data["build_features_config"] = _cfg(["body"])
    pd.testing.assert_series_equal(
        KpiRecipe.from_dict(data).rebuild(raw)["body_sma_03"], _build(raw, cfg)["body_sma_03"])
