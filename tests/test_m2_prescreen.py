"""Tests for the experimental M2 pre-screen (issue #312)."""
from __future__ import annotations

import numpy as np
import pytest

from forgedge import AlphaConfig, AlphaDiscovery, DiscoveryConfig, EventDiscovery, forge
from forgedge.alpha_discovery.models import TargetConfig
from forgedge.alpha_discovery.rotation_cache import SearchNullAccumulator
from forgedge.config_report import config_report
from forgedge.presets import forge_preset

from test_m2_fft_reuse import _table

_GRID = (1, 2, 3, 4)


@pytest.fixture(scope="module")
def pipeline():
    df = _table()
    ed = EventDiscovery(df.copy(), DiscoveryConfig(timestamp_col="open_dt"))
    return ed, ed.run()


def _cfg(tau):
    return AlphaConfig(asset="SYN", timeframe="1H", horizon_grid=_GRID, prescreen_min_t=tau)


class TestConfig:
    def test_off_by_default(self):
        assert AlphaConfig().prescreen_min_t is None
        for preset in ("sniper", "balanced", "sweep", "burst"):
            _, ac, _ = forge_preset(preset, "1H")
            assert ac.prescreen_min_t is None

    def test_preset_override(self):
        _, ac, _ = forge_preset("balanced", "1H", prescreen_min_t=1.0)
        assert ac.prescreen_min_t == 1.0

    def test_negative_rejected(self):
        with pytest.raises(ValueError):
            AlphaConfig(prescreen_min_t=-0.5)

    def test_fixed_target_rejected(self):
        with pytest.raises(ValueError, match="fixed_target"):
            AlphaConfig(
                prescreen_min_t=1.0,
                fixed_target=TargetConfig(horizon=3, min_return=0.01, side="long"),
            )

    def test_config_report_warns(self):
        ed, ac, rd = forge_preset("balanced", "1D", prescreen_min_t=1.0)
        codes = [(f.level, f.code) for f in config_report(ed, ac, rd, timeframe="1D").findings]
        assert ("WARN", "m2_prescreen_active") in codes
        ed, ac, rd = forge_preset("balanced", "1D")
        assert "m2_prescreen_active" not in [
            f.code for f in config_report(ed, ac, rd, timeframe="1D").findings
        ]


class TestAlphaDiscovery:
    def test_screened_contracts(self, pipeline):
        ed, cands = pipeline
        ad = AlphaDiscovery(ed.df, cands, _cfg(1e9))
        contracts = ad.run()
        assert ad.n_prescreened == len(cands) == len(contracts)
        for c in contracts:
            assert c.prescreened and c.status == "REJECTED" and not c.promoted
            assert c.alpha_score.grade == ""
            assert c.rejection_reasons and "pre-screened" in c.rejection_reasons[0]

    def test_screened_skip_search_null(self, pipeline):
        ed, cands = pipeline
        acc = SearchNullAccumulator()
        AlphaDiscovery(ed.df, cands, _cfg(1e9), search_null=acc).run()
        assert acc.n_used == 0

    def test_survivors_identical_to_unscreened(self, pipeline):
        # A kept candidate's derivation does not depend on the screen.
        ed, cands = pipeline
        plain = AlphaDiscovery(ed.df, cands, _cfg(None)).run()
        screened = AlphaDiscovery(ed.df, cands, _cfg(1.0)).run()
        kept = 0
        for a, b in zip(plain, screened):
            if b.prescreened:
                continue
            kept += 1
            assert a.derived_target.t_stat_by_h == b.derived_target.t_stat_by_h
            assert a.direction == b.direction
            assert a.derived_target.holding_period_h == b.derived_target.holding_period_h
        assert kept > 0

    def test_screen_statistic_zero_for_constant_excess(self):
        # Flat prices: Δ_h = 0 exactly on every horizon → both statistics 0.
        n, k = 200, 3
        L0 = np.zeros((n, k))
        valid = np.ones((n, k), dtype=bool)
        active = np.zeros(n, dtype=bool)
        active[::7] = True
        max_t, t_int = AlphaDiscovery._prescreen_stats(
            active, valid, L0, valid.sum(0).astype(float), L0.sum(0), [1, 2, 3],
        )
        assert max_t == 0.0 and t_int == 0.0

    def test_single_activation(self):
        # One active bar: no usable z_h (M2 needs two), so max|T_h| = 0; but
        # Δ_h is finite and the AUC route can still test the profile, so the
        # integrated statistic keeps the candidate (inf).
        n, k = 100, 2
        rng = np.random.default_rng(0)
        L0 = rng.normal(0, 0.01, (n, k))
        valid = np.ones((n, k), dtype=bool)
        active = np.zeros(n, dtype=bool)
        active[10] = True
        max_t, t_int = AlphaDiscovery._prescreen_stats(
            active, valid, L0, valid.sum(0).astype(float), L0.sum(0), [1, 2],
        )
        assert max_t == 0.0 and t_int == float("inf")


@pytest.mark.slow
class TestForge:
    @pytest.fixture(scope="class")
    @classmethod
    def result(cls):
        return forge(
            _table(n=1500, seed=9), asset="SYN", timeframe="1H",
            event_discovery_config=DiscoveryConfig(timestamp_col="open_dt"),
            alpha_config=_cfg(1.0),
            run_rule_discovery=False, run_registry=False, progress=False,
        )

    def test_null_marked_invalid(self, result):
        if result.calibration is not None:
            assert result.calibration.valid is False
        assert all(c.rotation_valid is False for c in result.promoted)

    def test_ledger_counts_screened(self, result):
        assert result.ledger.m2_prescreened == result.alpha_discovery.n_prescreened

    def test_screened_singles_not_composed(self, result):
        # Pass-1 screened singles carry no grade, so no composed candidate
        # may contain one of them as a component.
        screened = set()
        for c in result.grading_contracts or []:
            if c.prescreened:
                screened.add(c.event_expression)
        for cand in result.candidates:
            if len(cand.components) > 1:
                for comp in cand.components:
                    assert comp.expression not in screened
