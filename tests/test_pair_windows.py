"""Bounded-memory stratified pair order (#327) vs the full-list reference."""
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from forgedge.event_discovery import pair_windows as pw
from forgedge.event_discovery.and_composer import (
    _shuffle_order,
    _stratified_pair_order,
    _validity_mask,
)
from forgedge.event_discovery.models import EventComponent, RawEvent


def _pool(n, n_features=9, seed=0):
    """Events mixing plain, same-slot and native components."""
    rng = np.random.default_rng(seed)
    pool = []
    for i in range(n):
        transform = ("identity", "pctrank", "zscore", "binary_native", "categorical_onehot")[
            rng.integers(0, 5)]
        params = {"window": int(rng.integers(1, 3))} if transform in ("pctrank", "zscore") else {}
        pool.append(RawEvent(series=None, component=EventComponent(
            source_feature=f"f{rng.integers(0, n_features)}", transform=transform,
            transform_params=params, transformed_col=f"c{i}", threshold=float(i),
            threshold_type="x", direction="below", event_type="threshold", expression=f"c{i} < {i}",
        )))
    return pool


def _strata(pool, group, groups):
    names = sorted({e.component.source_feature for e in pool})
    label = np.array([names.index(e.component.source_feature) for e in pool])
    return pw.PairStrata(label=label, group=np.asarray(group), groups=groups)


def _reference(pool, group, groups, rng):
    """The full pair list, reordered by the per-pair ``stratify_fn`` loop."""
    position = {id(e): k for k, e in enumerate(pool)}
    wanted = tuple(sorted(groups))

    def key(a, b):
        if tuple(sorted((group[position[id(a)]], group[position[id(b)]]))) != wanted:
            return None
        return "|".join(sorted((a.component.source_feature, b.component.source_feature)))
    ii, jj = np.where(np.triu(_validity_mask(pool), k=1))
    return _stratified_pair_order(pool, ii, jj, key, rng)


@pytest.mark.parametrize("n", [2, 7, 120])
def test_validity_rows_match_the_full_mask(n):
    pool = _pool(n, seed=n)
    full = _validity_mask(pool)
    validity = pw.PairValidity(pool)
    np.testing.assert_array_equal(validity.rows(0, n), full)
    np.testing.assert_array_equal(np.array([validity.row(i) for i in range(n)]), full)


@pytest.mark.parametrize("groups", [(0, 0), (0, 1)], ids=["same", "mixed"])
@pytest.mark.parametrize("n,n_features", [(2, 1), (40, 1), (60, 4), (150, 12)])
@pytest.mark.parametrize("block,first,largest,table", [
    (500_000, 250_000, 4_000_000, 10**8),   # defaults: one window
    (97, 50, 300, 10**8),                   # many windows, then the table
    (97, 50, 300, 0),                       # many windows, never the table
    (1, 1, 1, 0),                           # one row per block, one rank per window
])
def test_same_order_and_generator_state(monkeypatch, groups, n, n_features, block, first, largest, table):
    monkeypatch.setattr(pw, "_BLOCK_CELLS", block)
    monkeypatch.setattr(pw, "_FIRST_WINDOW", first)
    monkeypatch.setattr(pw, "_MAX_WINDOW", largest)
    monkeypatch.setattr(pw, "_TABLE_MAX_PAIRS", table)
    pool = _pool(n, n_features, seed=n)
    group = np.random.default_rng(n).integers(0, 3, n)

    ref_rng, rng = np.random.default_rng(11), np.random.default_rng(11)
    ii, jj = _reference(pool, group, groups, ref_rng)
    after = None
    got_i, got_j = [np.empty(0, int)], [np.empty(0, int)]
    for wi, wj in pw.iter_stratified_pairs(
            pw.PairValidity(pool), _strata(pool, group, groups), rng, _shuffle_order):
        # The generator is fully advanced from the first window on.
        after = after if after is not None else rng.bit_generator.state
        got_i.append(wi)
        got_j.append(wj)
    np.testing.assert_array_equal(np.concatenate(got_i), ii)
    np.testing.assert_array_equal(np.concatenate(got_j), jj)
    assert rng.bit_generator.state == ref_rng.bit_generator.state
    if len(ii):
        assert after == ref_rng.bit_generator.state
    if first == 50 and len(ii) > 300:
        assert len(got_i) > 3, "fixture must span several windows"


@pytest.mark.parametrize("size", [1, 3, 10, 100])
def test_rechunk_equals_slicing_the_whole(size):
    parts = [np.arange(4), np.arange(4, 5), np.arange(5, 26), np.arange(26, 26)]
    chunks = list(pw.rechunk(((p, -p) for p in parts), size))
    whole = np.arange(26)
    expected = [whole[k:k + size] for k in range(0, 26, size)]
    assert len(chunks) == len(expected)
    for (ii, jj), e in zip(chunks, expected):
        np.testing.assert_array_equal(ii, e)
        np.testing.assert_array_equal(jj, -e)


def test_first_window_does_not_hold_the_pair_list(monkeypatch):
    """4.5 million pairs: listing them takes over 70 MB for the indices alone."""
    monkeypatch.setattr(pw, "_FIRST_WINDOW", 20_000)
    n = 3000
    pool = _pool(n, n_features=40)
    strata = _strata(pool, np.zeros(n, int), (0, 0))
    validity = pw.PairValidity(pool)
    tracemalloc.start()
    try:
        ii, _ = next(pw.iter_stratified_pairs(
            validity, strata, np.random.default_rng(0), _shuffle_order))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert 0 < len(ii) <= 20_000
    assert peak < 60e6
