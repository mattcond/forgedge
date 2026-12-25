"""Regression tests for the AND-composition speed-up.

* bit-packed chunk evaluation vs the dense uint8 path (pairs, triples,
  Jaccard filter, gate=None, episode gaps);
* contiguous-month counts vs the one-hot matmul;
* grade-guided composition end to end, pairs read in windows (#327) vs the
  full list ordered by the per-pair ``stratify_fn`` loop.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from forgedge.event_discovery import and_composer as acm
from forgedge.event_discovery import bitpack as bp
from forgedge.event_discovery import pair_windows as pw
from forgedge.event_discovery.and_composer import (
    ANDComposer,
    _build_one_hot_f32,
    _MonthCounter,
)
from forgedge.event_discovery.consistency_gate import ConsistencyGate
from forgedge.event_discovery.models import EventComponent, GateParams, RawEvent


def _events(n=2000, k=24, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="1h")
    evs = []
    for i in range(k):
        p = rng.uniform(0.05, 0.4)
        v = (rng.random(n) < p).astype(float)
        # bursty runs so episodes differ from bars
        for s in rng.integers(0, n - 5, 20):
            v[s:s + int(rng.integers(1, 5))] = 1.0
        v[rng.random(n) < 0.01] = np.nan
        comp = EventComponent(
            source_feature=f"feat_{i % 9}", transform=("identity", "pctrank", "zscore")[i % 3],
            transform_params={"window": 10 + i}, transformed_col=f"c{i}", threshold=float(i),
            threshold_type="distributional_p10", direction="below", event_type="threshold",
            expression=f"c{i} < {i}",
        )
        evs.append(RawEvent(series=pd.Series(v, index=idx, name=f"c{i}"), component=comp))
    return evs, pd.Series(idx)


def _digest(events):
    return [(e.component.expression, e.series.to_numpy().tobytes(), repr(e.gate_result))
            for e in events]


@pytest.mark.parametrize("max_components", [2, 3])
@pytest.mark.parametrize("gap", [0, 1, 3])
@pytest.mark.parametrize("jaccard", [None, 0.5])
@pytest.mark.parametrize("use_gate", [True, False])
def test_packed_equals_dense(monkeypatch, max_components, gap, jaccard, use_gate):
    evs, ts = _events()
    gate = ConsistencyGate(GateParams(min_tpm=1.0, episode_gap=gap))
    kw = dict(max_components=max_components, max_constituent_jaccard=jaccard)
    if not use_gate:
        kw["gate"] = None
    monkeypatch.setattr(acm, "_USE_PACKED", False)
    dense = ANDComposer(gate).compose(evs, ts, **kw)
    monkeypatch.setattr(acm, "_USE_PACKED", True)
    packed = ANDComposer(gate).compose(evs, ts, **kw)
    assert len(dense) > 0
    assert _digest(packed) == _digest(dense)


def test_packed_small_chunks(monkeypatch):
    # Chunk boundaries and caps exercised with tiny chunks.
    evs, ts = _events(n=777, k=16, seed=3)
    gate = ConsistencyGate(GateParams(min_tpm=0.5))
    monkeypatch.setattr(acm, "_pair_chunk_size", lambda n: 7)
    out = {}
    for flag in (False, True):
        monkeypatch.setattr(acm, "_USE_PACKED", flag)
        out[flag] = _digest(ANDComposer(gate).compose(
            evs, ts, max_components=3, max_pairs=40, max_triples=15))
    assert out[True] == out[False]


def test_month_counter_matches_matmul():
    rng = np.random.default_rng(1)
    for _ in range(30):
        n, nm = int(rng.integers(5, 3000)), int(rng.integers(1, 30))
        mi = np.sort(rng.integers(0, nm, n))
        oh = _build_one_hot_f32(mi, nm)
        mc = _MonthCounter(mi, nm, oh)
        a = (rng.random((int(rng.integers(0, 9)), n)) < 0.3).astype(np.uint8)
        np.testing.assert_array_equal(mc(a), a.astype(np.float64) @ oh)
        if mc.blocks is not None:
            pc = bp.PackedMonthCounter(mc.blocks[0], mc.blocks[1], n, nm)
            np.testing.assert_array_equal(pc(bp.pack_rows(a)), a.astype(np.float64) @ oh)
    unsorted = np.array([0, 2, 1, 1])
    assert _MonthCounter(unsorted, 3, _build_one_hot_f32(unsorted, 3)).blocks is None


def test_packed_episode_starts_and_counts():
    from forgedge.episodes import episode_starts
    rng = np.random.default_rng(2)
    for gap in (-1, 0, 1, 2, 5, 62):
        for _ in range(20):
            n, K = int(rng.integers(1, 500)), int(rng.integers(1, 6))
            a = rng.random((K, n)) < rng.uniform(0, 0.8)
            P = bp.pack_rows(a)
            np.testing.assert_array_equal(bp.row_counts(P), a.sum(axis=1))
            S = bp.episode_starts_packed(P, gap)
            got = np.stack([bp.unpack_row(S[r], n) for r in range(K)]).astype(bool)
            np.testing.assert_array_equal(got, episode_starts(a, gap))
    assert bp.episode_starts_packed(bp.pack_rows(np.ones((1, 10), bool)), 63) is None


def test_popcount_fallback_matches(monkeypatch):
    rng = np.random.default_rng(4)
    w = rng.integers(0, 2**63, size=(5, 7), dtype=np.uint64)
    fast = bp.popcount(w).astype(int)
    monkeypatch.setattr(bp, "_HAS_BITWISE_COUNT", False)
    np.testing.assert_array_equal(bp.popcount(w).astype(int), fast)


def _with_stratify_fn(monkeypatch):
    """Make ``compose()`` take its ``stratify_fn`` branch (full pair list, one
    Python call per pair) for the strata given as ``pair_strata_fn``."""
    original = ANDComposer.compose
    calls = []

    def compose(self, events, *args, pair_strata_fn=None, pool_selector=None, **kw):
        strata = pair_strata_fn(pool_selector(events))
        position = {id(e): k for k, e in enumerate(events)}
        wanted = tuple(sorted(strata.groups))
        calls.append(wanted)

        def stratify(a, b):
            i, j = position[id(a)], position[id(b)]
            if tuple(sorted((strata.group[i], strata.group[j]))) != wanted:
                return None
            return tuple(sorted((strata.label[i], strata.label[j])))
        return original(self, events, *args, stratify_fn=stratify,
                        pool_selector=pool_selector, **kw)
    monkeypatch.setattr(ANDComposer, "compose", compose)
    return calls


def test_stratify_fn_and_pair_strata_fn_are_exclusive():
    evs, ts = _events(n=200, k=4)
    with pytest.raises(ValueError, match="mutually exclusive"):
        ANDComposer().compose(evs, ts, stratify_fn=lambda a, b: "x", pair_strata_fn=lambda p: None)


def test_grade_guided_compose_vectorised_strata(monkeypatch):
    """End to end: grade-guided composition reading pairs in windows (#327)
    equals the full pair list ordered by the per-pair ``stratify_fn`` loop,
    whether the caps stop it early or never bind."""
    from forgedge import AlphaConfig, AlphaDiscovery, DiscoveryConfig, EventDiscovery
    from forgedge.composition import GradePairingConfig, grade_guided_compose
    from test_m2_fft_reuse import _table

    df = _table(n=1500, seed=9)
    ed = EventDiscovery(df.copy(), DiscoveryConfig(timestamp_col="open_dt", max_and_components=1))
    cands = ed.run()
    contracts = AlphaDiscovery(ed.df, cands, AlphaConfig(asset="S", timeframe="1H",
                                                         horizon_grid=(1, 2, 3, 4))).run()
    ts = pd.Series(pd.to_datetime(df["open_dt"]).to_numpy())
    gate = ConsistencyGate(GateParams())
    for mc in (2, 3):
        for cap in (5, 10**6):
            cfg = replace(GradePairingConfig(), max_components=mc, per_stratum_pair_cap=cap,
                          per_stratum_triple_cap=min(cap, 200), exhaustive_safety_cap=min(cap, 2000),
                          adjacency={**GradePairingConfig().adjacency, "D": ("D",)})
            windows = grade_guided_compose(cands, contracts, ts, cfg, gate)
            with monkeypatch.context() as m:
                m.setattr(pw, "_BLOCK_CELLS", 1000)
                m.setattr(pw, "_FIRST_WINDOW", 700)
                m.setattr(pw, "_MAX_WINDOW", 5000)
                small = grade_guided_compose(cands, contracts, ts, cfg, gate)
            with monkeypatch.context() as m:
                calls = _with_stratify_fn(m)
                full = grade_guided_compose(cands, contracts, ts, cfg, gate)
            assert calls, "the reference path must have run"
            assert full
            digest = [(c.expression, c.event_series.to_numpy().tobytes()) for c in full]
            for other in (windows, small):
                assert [(c.expression, c.event_series.to_numpy().tobytes()) for c in other] == digest
