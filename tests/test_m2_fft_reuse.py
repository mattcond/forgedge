"""Regression tests for the M2 rotation-null reuse of issue #300.

Two optimisations, both required to leave every result unchanged:

1. :class:`RotationNullCache` — pass 2 reuses pass 1's target derivation for an
   identical event instead of re-running its rotation-null FFT;
2. :class:`SearchNullAccumulator` — the search-level fast rotation null is
   accumulated during M2 instead of re-running every FFT in a separate
   :class:`FastRotationNull` pass.

Each is checked against the reference (non-optimised) path, plus the purge
alignment the fused path relies on: ``FastRotationNull`` now widens the purge
to the enriched horizons exactly like Alpha Discovery, so its row 0 reproduces
the contracts' ``t_stat_by_h``.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from forgedge import AlphaConfig, AlphaDiscovery, DiscoveryConfig, EventDiscovery
from forgedge.alpha_discovery.models import TargetConfig
from forgedge.alpha_discovery.rotation_cache import (
    RotationNullCache,
    SearchNullAccumulator,
)
from forgedge.calibration import FastRotationNull, contract_abs_z
import forgedge.calibration.fast_null as fast_null_mod
from forgedge.timebudget import TimeBudget


def _table(n=1800, seed=5, k=0.02):
    """Mean-reversion KPI table with a windowed feature name (enrichment)."""
    rng = np.random.default_rng(seed)
    feat = rng.uniform(0.0, 1.0, n)
    noise = rng.normal(0.0, 0.004, n)
    r = np.empty(n)
    r[0] = 0.0
    r[1:] = -k * (feat[:-1] - 0.5) + noise[1:]
    close = 100.0 * np.exp(np.cumsum(r))
    feat2 = pd.Series(feat).rolling(12, min_periods=1).mean().to_numpy()
    return pd.DataFrame(
        {
            "open_dt": pd.date_range("2023-01-01", periods=n, freq="1h"),
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.abs(rng.normal(1e6, 1e5, n)),
            "feat": feat,
            # The "_12" suffix gives the event a dominant window of 12 bars,
            # so per-event enrichment adds horizons 6/12/24 — past the grid.
            "feat_sma_12": feat2,
        }
    )


# A short grid so enrichment reaches past max(grid) (the purge-widening case).
_CFG = AlphaConfig(asset="SYN", timeframe="1H", horizon_grid=(1, 2, 3, 4))


@pytest.fixture(scope="module")
def pipeline():
    df = _table()
    ed = EventDiscovery(df.copy(), DiscoveryConfig(timestamp_col="open_dt"))
    cands = ed.run()
    assert len(cands) >= 4
    # The session budget forge() builds: purge sized on the configured grid.
    budget = TimeBudget.build(
        n_bars=len(ed.df), train_ratio=_CFG.train_ratio,
        horizon_bars=max(_CFG.horizon_grid), embargo_bars=_CFG.embargo_bars,
    )
    return ed, cands, budget


def _fast_null_best(frame, cands, cfg, budget, monkeypatch):
    """Run the standalone FastRotationNull and capture its S(k) vector."""
    captured = {}
    orig = fast_null_mod.search_null_report

    def spy(best, n_used, promoted, alpha=0.05, **kw):
        captured["best"] = None if best is None else best.copy()
        captured["n_used"] = n_used
        return orig(best, n_used, promoted, alpha, **kw)

    monkeypatch.setattr(fast_null_mod, "search_null_report", spy)
    report = FastRotationNull(frame, cands, cfg, time_budget=budget).run([])
    monkeypatch.setattr(fast_null_mod, "search_null_report", orig)
    return captured["best"], report


def _profile(contracts):
    out = []
    for c in contracts:
        d = c.derived_target
        out.append((
            c.event_candidate_id, d.holding_period_h, d.direction,
            d.t_stat_by_h, d.p_value_by_h, d.advantage_by_h, d.sell_pct,
            d.h_sig, d.p_auc, c.alpha_score.grade if c.alpha_score else None,
            c.status,
        ))
    return out


def _assert_profiles_equal(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        for u, v in zip(x, y):
            if isinstance(u, dict):
                assert u.keys() == v.keys()
                np.testing.assert_allclose(
                    list(u.values()), list(v.values()), rtol=1e-12, atol=0,
                    equal_nan=True,
                )
            elif isinstance(u, float):
                np.testing.assert_allclose(u, v, rtol=1e-12, equal_nan=True)
            else:
                assert u == v


class TestPurgeAlignment:
    def test_enrichment_reaches_past_session_purge(self, pipeline):
        ed, cands, budget = pipeline
        ad = AlphaDiscovery(ed.df, cands, _CFG, time_budget=budget)
        ad.run()
        # Precondition of the regression: M2 widened the session purge.
        assert ad._budget.purge_bars > budget.purge_bars

    def test_fast_null_row0_matches_contracts(self, pipeline, monkeypatch):
        ed, cands, budget = pipeline
        ad = AlphaDiscovery(ed.df, cands, _CFG, time_budget=budget)
        contracts = ad.run()
        best, report = _fast_null_best(ed.df, cands, _CFG, budget, monkeypatch)
        real = max(contract_abs_z(c) for c in contracts)
        assert report.real_stats["abs_z"] == pytest.approx(real, rel=1e-9)


class TestFusedSearchNull:
    def test_accumulator_equals_fast_null(self, pipeline, monkeypatch):
        ed, cands, budget = pipeline
        acc = SearchNullAccumulator()
        AlphaDiscovery(ed.df, cands, _CFG, time_budget=budget, search_null=acc).run()
        ref, _ = _fast_null_best(ed.df, cands, _CFG, budget, monkeypatch)
        assert acc.valid
        np.testing.assert_allclose(acc.best, ref, rtol=1e-12, atol=0)

    def test_accumulator_does_not_change_contracts(self, pipeline):
        ed, cands, budget = pipeline
        plain = AlphaDiscovery(ed.df, cands, _CFG, time_budget=budget).run()
        fused = AlphaDiscovery(
            ed.df, cands, _CFG, time_budget=budget,
            search_null=SearchNullAccumulator(),
        ).run()
        _assert_profiles_equal(_profile(plain), _profile(fused))

    def test_fixed_target_without_diagnostic(self, pipeline, monkeypatch):
        # No target derivation runs, but the search null still needs every
        # candidate's per-shift statistic.
        ed, cands, budget = pipeline
        cfg = AlphaConfig(
            asset="SYN", timeframe="1H", horizon_grid=(1, 2, 3, 4),
            fixed_target=TargetConfig(horizon=3, min_return=0.002, side="long"),
            fixed_target_diagnostic=False,
        )
        acc = SearchNullAccumulator()
        AlphaDiscovery(ed.df, cands, cfg, time_budget=budget, search_null=acc).run()
        ref, _ = _fast_null_best(ed.df, cands, cfg, budget, monkeypatch)
        np.testing.assert_allclose(acc.best, ref, rtol=1e-12, atol=0)


class TestTwoPassReuse:
    @pytest.fixture(scope="class")
    @classmethod
    def two_pass(cls, pipeline):
        ed, cands, budget = pipeline
        singles = cands[: len(cands) // 2]
        extra = cands[len(cands) // 2:]
        cache = RotationNullCache()
        acc1 = SearchNullAccumulator()
        c1 = AlphaDiscovery(
            ed.df, singles, _CFG, time_budget=budget,
            rotation_cache=cache, search_null=acc1,
        ).run()
        pool = singles + extra
        acc2 = acc1.seeded()
        hits_before = cache.hits
        c2 = AlphaDiscovery(
            ed.df, pool, _CFG, time_budget=budget,
            rotation_cache=cache, search_null=acc2,
        ).run()
        return ed, budget, singles, pool, cache, acc2, cache.hits - hits_before, c1, c2

    def test_pass2_reuses_every_single(self, two_pass):
        _, _, singles, _, _, _, hits, _, _ = two_pass
        assert hits >= len(singles)

    def test_pass2_contracts_identical_to_fresh_run(self, two_pass):
        ed, budget, _, pool, _, _, _, _, c2 = two_pass
        fresh = AlphaDiscovery(ed.df, pool, _CFG, time_budget=budget).run()
        _assert_profiles_equal(_profile(fresh), _profile(c2))

    def test_cached_targets_are_not_shared(self, two_pass):
        _, _, singles, _, _, _, _, c1, c2 = two_pass
        for a, b in zip(c1, c2[: len(singles)]):
            assert a.derived_target is not b.derived_target

    def test_seeded_null_equals_fast_null_on_pool(self, two_pass, monkeypatch):
        ed, budget, _, pool, _, acc2, _, _, _ = two_pass
        ref, _ = _fast_null_best(ed.df, pool, _CFG, budget, monkeypatch)
        assert acc2.valid
        np.testing.assert_allclose(acc2.best, ref, rtol=1e-12, atol=0)

    def test_seed_absent_from_pool_is_invalid(self, pipeline):
        ed, cands, _ = pipeline
        # A purge already wider than every enriched horizon: both passes share
        # one axis, so the seed is kept (not reset) and must be caught.
        budget = TimeBudget.build(
            n_bars=len(ed.df), train_ratio=_CFG.train_ratio, horizon_bars=400,
        )
        acc1 = SearchNullAccumulator()
        AlphaDiscovery(ed.df, cands[:3], _CFG, time_budget=budget, search_null=acc1).run()
        acc2 = acc1.seeded()
        AlphaDiscovery(ed.df, cands[3:], _CFG, time_budget=budget, search_null=acc2).run()
        assert not acc2.valid

    def test_cache_uncovered_hit_is_recomputed(self, pipeline):
        # A cache entry whose contribution is not in this pass's accumulator
        # (include_singles_in_pass2=False) must not be served.
        ed, cands, budget = pipeline
        cache = RotationNullCache()
        AlphaDiscovery(ed.df, cands, _CFG, time_budget=budget, rotation_cache=cache).run()
        hits = cache.hits
        acc = SearchNullAccumulator()
        AlphaDiscovery(
            ed.df, cands, _CFG, time_budget=budget, rotation_cache=cache, search_null=acc,
        ).run()
        assert acc.n_used > 0
        # Duplicate masks within the pool can hit once covered; never all.
        assert cache.hits - hits < len(cands)

    def test_cache_cleared_on_other_prices(self, pipeline):
        ed, cands, budget = pipeline
        cache = RotationNullCache()
        AlphaDiscovery(ed.df, cands, _CFG, time_budget=budget, rotation_cache=cache).run()
        first_misses = cache.misses
        other = ed.df.copy()
        other["close"] = other["close"] * 1.0001 + 0.01
        AlphaDiscovery(other, cands, _CFG, time_budget=budget, rotation_cache=cache).run()
        # Nothing from the first frame is served: every distinct event is
        # derived again on the new prices.
        assert cache.misses - first_misses == first_misses


@pytest.mark.slow
class TestForgeEndToEnd:
    """forge() with both optimisations on vs off: identical results."""

    @staticmethod
    def _run(monkeypatch, on: bool, two_pass: bool):
        from forgedge import forge
        ff = sys.modules["forgedge.forge"]
        monkeypatch.setattr(ff, "_M2_ROTATION_CACHE", on)
        monkeypatch.setattr(ff, "_FUSE_FAST_NULL", on)
        df = _table(n=1500, seed=9)
        return forge(
            df, asset="SYN", timeframe="1H",
            event_discovery_config=DiscoveryConfig(timestamp_col="open_dt"),
            alpha_config=AlphaConfig(asset="SYN", timeframe="1H", horizon_grid=(1, 2, 3, 4)),
            two_pass_composition=two_pass,
            run_rule_discovery=False, run_registry=False, progress=False,
        )

    @pytest.mark.parametrize("two_pass", [True, False])
    def test_same_contracts_and_null(self, monkeypatch, two_pass):
        off = self._run(monkeypatch, False, two_pass)
        on = self._run(monkeypatch, True, two_pass)
        _assert_profiles_equal(_profile(off.contracts), _profile(on.contracts))
        if off.calibration is None:
            assert on.calibration is None
            return
        a, b = off.calibration, on.calibration
        np.testing.assert_allclose(
            a.null_arrays["abs_z"], b.null_arrays["abs_z"], rtol=1e-12, atol=0
        )
        assert a.real_stats["abs_z"] == pytest.approx(b.real_stats["abs_z"], rel=1e-12)
        assert a.tippett_p == b.tippett_p
        for x, y in zip(off.promoted, on.promoted):
            assert x.rotation_p == y.rotation_p
            assert x.rotation_threshold == pytest.approx(y.rotation_threshold, rel=1e-12)
