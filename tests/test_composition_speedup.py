"""Regression tests for the AND-composition speed-up.

* bit-packed chunk evaluation vs the dense uint8 path (pairs, triples,
  Jaccard filter, gate=None, episode gaps);
* contiguous-month counts vs the one-hot matmul;
* vectorised stratified pair order (``batch_codes``) vs the per-pair
  ``stratify_fn`` loop;
* grade-guided composition end to end, vectorised vs per-pair strata.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from forgedge.event_discovery import and_composer as acm
from forgedge.event_discovery import bitpack as bp
from forgedge.event_discovery.and_composer import (
    ANDComposer,
    _build_one_hot_f32,
    _MonthCounter,
    _stratified_pair_order,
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


def test_stratified_order_batch_codes_matches_loop():
    rng = np.random.default_rng(5)
    pool = list(range(60))
    feats = rng.integers(0, 12, len(pool))
    grade = rng.choice(["A", "B", "C", "X"], len(pool))
    names = [f"f{v}" for v in feats]

    def fn(a, b):
        if grade[a] == "X" or grade[b] == "X" or grade[a] != grade[b]:
            return None
        return "|".join(sorted((names[a], names[b])))

    def batch(pool_, ii, jj):
        keys = [fn(int(i), int(j)) for i, j in zip(ii, jj)]
        code = {}
        return np.array([-1 if k is None else code.setdefault(k, len(code)) for k in keys])

    ii, jj = np.where(np.triu(np.ones((len(pool), len(pool)), bool), k=1))
    perm = np.random.default_rng(9).permutation(len(ii))
    ii, jj = ii[perm], jj[perm]

    def plain(a, b):
        return fn(a, b)

    def vec(a, b):
        return fn(a, b)
    vec.batch_codes = batch

    r1 = _stratified_pair_order(pool, ii, jj, plain, np.random.default_rng(7))
    r2 = _stratified_pair_order(pool, ii, jj, vec, np.random.default_rng(7))
    np.testing.assert_array_equal(r1[0], r2[0])
    np.testing.assert_array_equal(r1[1], r2[1])


def test_grade_guided_compose_vectorised_strata(monkeypatch):
    """End to end: grade-guided composition with its vectorised strata equals
    the per-pair path (batch_codes disabled)."""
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
        cfg = replace(GradePairingConfig(), max_components=mc)
        fast = grade_guided_compose(cands, contracts, ts, cfg, gate)
        monkeypatch.setattr(acm, "_stratified_pair_order_codes",
                            lambda *a, **k: (_ for _ in ()).throw(AssertionError))
        # Strip the fast path: stratify_fn without batch_codes.
        real = acm._stratified_pair_order

        def no_batch(pool, ii, jj, fn, rng):
            plain = (lambda a, b: fn(a, b))
            return real(pool, ii, jj, plain, rng)
        monkeypatch.setattr(acm, "_stratified_pair_order", no_batch)
        slow = grade_guided_compose(cands, contracts, ts, cfg, gate)
        monkeypatch.undo()
        assert [(c.expression, c.event_series.to_numpy().tobytes()) for c in fast] == \
            [(c.expression, c.event_series.to_numpy().tobytes()) for c in slow]
