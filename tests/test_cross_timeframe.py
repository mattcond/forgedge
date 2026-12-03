"""Cross-timeframe pairing (#311) — base-timeframe column vs re-aggregated one.

1. pairs are generated (same indicator at any period, price vs re-aggregated
   MA, price within re-aggregated bands), always base vs *one* timeframe, and
   rebuilt by ``EventCandidate.apply``'s feature builder without look-ahead;
2. an event on a cross-timeframe feature passes the recipe round-trip;
3. without re-aggregated columns, or with ``cross_timeframe_pairing=False``,
   nothing changes.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from forgedge import DiscoveryConfig, EventDiscovery, build_features
from forgedge.event_discovery.classifier import TypeClassifier
from forgedge.event_discovery.feature_generator import FeatureGenerator
from forgedge.event_discovery.models import EventComponent, GateParams, build_feature_series
from forgedge.kpi_builder import MultiTimeframeConfig
from forgedge.kpi_builder.multi_timeframe import split_mtf_suffix

from test_multi_timeframe import _candles

MTF = MultiTimeframeConfig("1H", ["4H", "1D"])


def _kpi(c, mtf=MTF):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_features(c, timestamp_col="ts", multi_timeframe=mtf).drop(columns=["ts"])


def _gen(kpi, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return FeatureGenerator().generate(kpi, TypeClassifier().fit(kpi), **kw)


def _component(name, feat):
    return EventComponent(
        source_feature=name, transform="identity", transform_params=dict(feat.params),
        transformed_col=name, threshold=0.0, threshold_type="x", direction="below",
        event_type="threshold", expression="x", source_cols=list(feat.source_cols),
    )


@pytest.fixture(scope="module")
def generated():
    c = _candles(n=24 * 90, gaps=False)
    kpi = _kpi(c)
    ext, meta = _gen(kpi)
    return c, kpi, ext, meta


def _xtf(meta):
    return [m for m in meta if "_xtf_" in m]


def test_pair_kinds_and_operands(generated):
    _, kpi, _, meta = generated
    names = set(_xtf(meta))
    for suf in ("_SUC4H", "_SUC1D"):
        # same indicator, same and different period
        assert f"ratio_close_ema25_ema25_xtf{suf}" in names
        assert f"diffnorm_close_ema09_ema96_xtf{suf}" in names
        assert f"diffnorm_close_rsi14_rsi14_xtf{suf}" in names
        assert f"diffnorm_close_ret03_ret12_xtf{suf}" in names
        # price vs re-aggregated MA, price within re-aggregated bands
        assert f"spread_close_ema96_xtf{suf}" in names
        assert f"bb_pct_b_close_20_xtf{suf}" in names
    # ratio only on positive levels — never on oscillators / returns
    assert not [n for n in names if n.startswith("ratio_") and ("_rsi" in n or "_ret" in n)]
    for name in names:
        srcs = meta[name].source_cols
        tfs = [split_mtf_suffix(s)[2] if split_mtf_suffix(s) else "base" for s in srcs]
        assert tfs[0] == "base", (name, srcs)              # base operand first
        higher = set(tfs[1:])
        assert len(higher) == 1 and "base" not in higher, (name, srcs)  # one timeframe
        assert name.endswith(higher.pop())
        assert all(s in kpi.columns for s in srcs)


def test_replay_rebuilds_every_pair(generated):
    _, kpi, ext, meta = generated
    for name in _xtf(meta):
        got = build_feature_series(_component(name, meta[name]), kpi)
        np.testing.assert_allclose(got.to_numpy(float), ext[name].to_numpy(float),
                                   rtol=0, atol=1e-12, equal_nan=True, err_msg=name)


def test_no_lookahead(generated):
    c, _, _, meta = generated
    full_kpi = _kpi(c)
    names = _xtf(meta)
    for cut in (24 * 20 + 5, 24 * 47 + 13, len(c) - 3):
        part = _kpi(c.iloc[:cut])
        for name in names:
            comp = _component(name, meta[name])   # in-sample params (diffnorm std)
            a = build_feature_series(comp, part).to_numpy(float)
            b = build_feature_series(comp, full_kpi).to_numpy(float)[:cut]
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12, equal_nan=True, err_msg=name)


def test_flag_off_and_no_mtf_unchanged(generated):
    c, kpi, _, meta = generated
    _, off = _gen(kpi, cross_timeframe_pairing=False)
    assert not _xtf(off)
    assert set(off) == set(meta) - set(_xtf(meta))
    base = _kpi(c, mtf=None)
    e1, m1 = _gen(base)
    e2, m2 = _gen(base, cross_timeframe_pairing=False)
    assert list(m1) == list(m2)
    pd.testing.assert_frame_equal(e1, e2)


def test_discovery_config_flag(generated):
    _, kpi, _, _ = generated
    gp = GateParams(min_tpm=2.0, max_dispersion=3.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        off = EventDiscovery(kpi.copy(), DiscoveryConfig(timestamp_col="open_dt", gate_params=gp,
                                                         cross_timeframe_pairing=False)).run()
    assert not [x for x in off for comp in x.components if "_xtf_" in comp.source_feature]


def test_recipe_round_trip():
    from forgedge.deployment import minimal_kpi_recipe, verify_kpi_recipe

    c = _candles(n=24 * 240, gaps=False)
    kpi = _kpi(c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cands = EventDiscovery(kpi, DiscoveryConfig(
            timestamp_col="open_dt", max_and_components=1,
            gate_params=GateParams(min_tpm=2.0, max_dispersion=3.0))).run()
    xtf = [x for x in cands if any("_xtf_" in comp.source_feature for comp in x.components)]
    assert xtf, "fixture must produce events on cross-timeframe features"
    candles = c.rename(columns={"ts": "open_dt"})
    picked = {}
    for cand in xtf:   # one candidate per pair kind
        picked.setdefault(cand.components[0].source_feature.split("_")[0], cand)
    for cand in picked.values():
        recipe = minimal_kpi_recipe(cand, multi_timeframe=MTF)
        assert recipe.is_complete and recipe.multi_timeframe
        again = type(recipe).from_json(recipe.to_json())
        rebuilt = again.rebuild(candles)
        for col in cand.components[0].source_cols:
            np.testing.assert_allclose(rebuilt[col].to_numpy(), kpi[col].to_numpy(),
                                       rtol=0, atol=1e-12, equal_nan=True)
        check = verify_kpi_recipe(cand, again, kpi)
        assert check.matches, check
