"""Main AlphaDiscovery orchestrator — FORGE pipeline Modulo 2.

Consumes the ``EventCandidate`` list produced by Event Discovery, reconstructs
each event (and its underlying continuous feature) on the KPI table, **derives
the economic target per event from the data**, validates it out-of-sample, and
compiles an ``AlphaContract`` per candidate.

Alpha Discovery takes no economic parameters as input.  For every candidate it
scans ``AlphaConfig.horizon_grid`` on the in-sample window (the first
``train_ratio`` of the table) and derives:

* ``holding_period_h`` — the horizon with the maximum ``|z_h|``, the **excess
  log-return** ``Δ_h = μ_cond_h − μ_base_h`` standardised by a circular-rotation
  null (autocorrelation-robust, so clustered events don't pin ``h*`` to the
  grid edge);
* ``sell_pct``         — the ``q``-quantile of the Maximum Favorable Excursion
  (MFE) at ``h*`` across active IS bars;
* ``direction``        — the sign of the excess log-return ``Δ_h*``.  Working
  in log-space excess (conditional minus unconditional) strips the asset's
  drift, so a rule reads *short* in a bull run and *long* in a flat market
  from the data alone — never imposed a priori.

Every in-sample measure (IC, win rate, lift, Cohen's d, regime sensitivity)
is computed at the derived target.  The held-out temporal tail replays the
derived target out-of-sample, recording the OOS advantage.  All directed
contracts receive a grade (A–D) and are handed to Rule Discovery; statistical
measures inform the grade but do not gate promotion.

The flow is strictly sequential: regimes come from Market Context, events come
from Event Discovery — Alpha Discovery re-derives neither.  It evaluates each
candidate as an activation function on the candles it observes (a deterministic
replay of the event's frozen parameters, reusing the cached ``event_series``
verbatim when the candle set is identical), reads the ``regime`` column from the
enriched table, and reads the underlying feature columns from Event Discovery's
post-pipeline table.

Usage
-----
    from forgedge import EventDiscovery, MarketContext, AlphaDiscovery, AlphaConfig

    enriched = MarketContext(kpi).run()          # Modulo 0 — adds 'regime'
    ed = EventDiscovery(enriched)
    candidates = ed.run()                        # Modulo 1 — Event Candidates

    ad = AlphaDiscovery(ed.df, candidates, AlphaConfig(asset="ADAUSDC"))
    contracts = ad.run()                # all evaluated contracts
    promoted = ad.promoted_contracts()  # status == "HYPOTHESIS"
"""
from __future__ import annotations

import logging
import math
import warnings
from dataclasses import replace
from datetime import date
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..event_discovery.discovery import _infer_timestamp_unit
from ..event_discovery.models import EventCandidate, build_feature_series
from . import stats
from .market_structure import analyse_market_structure
from .rotation_cache import RotationNullCache, SearchNullAccumulator, search_score
from .models import (
    AlphaConfig,
    AlphaContract,
    AlphaScore,
    DerivedTarget,
    EventStats,
    ICResult,
    MarketStructure,
    TargetConfig,
    OOSValidation,
    RegimeAnalysis,
    RegimeStat,
)
from ..timebudget import TimeBudget
from ..resolver import measure_bar_hours, resolve_config
from .target import (
    forward_log_returns,
    forward_returns,
    proj_log_excess,
    proj_warmup_bars,
)

logger = logging.getLogger(__name__)


# Non-parametrizable floor: below this count the t-test is numerically
# unreliable regardless of the p-value.  Not a hard gate — triggers a
# diagnostic warning only.
_MIN_STATS_CASES: int = 10


def enriched_horizons(
    cands, cfg, split: int, base: Optional[List[int]] = None
) -> Tuple[List[int], Dict[str, List[int]]]:
    """Per-event horizon enrichment from the events' structural timescale.

    For every candidate whose :meth:`EventCandidate.dominant_window` is
    positive, the horizons ``round(m · w)`` (one per multiplier in
    ``cfg.horizon_enrichment``) are **added** to the base grid — a union,
    never a restriction — capped at ``split // cfg.horizon_enrichment_min_obs``
    so an added horizon always leaves enough non-overlapping forward windows
    in the IS span to be measurable.

    Returns ``(all_h, extras)``: the sorted union of every horizon any
    candidate will scan, and a ``event_id -> sorted extra horizons`` map
    (candidates absent from the map scan the base grid only).  Shared by
    :class:`AlphaDiscovery` and the fast rotation null so the two can never
    disagree on a candidate's search set.
    """
    base = sorted({int(h) for h in (base if base is not None else cfg.horizon_grid)})
    base_set = set(base)
    extras: Dict[str, List[int]] = {}
    mults = tuple(getattr(cfg, "horizon_enrichment", None) or ())
    if mults:
        min_obs = max(int(getattr(cfg, "horizon_enrichment_min_obs", 20)), 1)
        h_cap = max(max(base), int(split) // min_obs)
        for cand in cands:
            w = cand.dominant_window()
            if w <= 0:
                continue
            hs = sorted(
                h for h in {int(round(m * w)) for m in mults}
                if 1 <= h <= h_cap and h not in base_set
            )
            if hs:
                extras[cand.event_id] = hs
    all_h = sorted(base_set | {h for hs in extras.values() for h in hs})
    return all_h, extras


def resolve_search_axis(
    cands, cfg, n_bars: int, time_budget: Optional[TimeBudget] = None
) -> Tuple[List[int], List[int], Dict[str, List[int]], TimeBudget]:
    """The in-sample axis Alpha Discovery scans: horizons, enrichment, budget.

    Returns ``(horizons, all_h, extras, budget)``:

    * ``horizons`` — the base grid (``cfg.horizon_grid``, plus the fixed
      target's horizon in fixed-target mode);
    * ``all_h`` / ``extras`` — :func:`enriched_horizons` on that base;
    * ``budget`` — the effective :class:`TimeBudget`: the session's (or one
      built from the config), with the purge widened to ``max(all_h)`` when
      the enrichment reaches past the horizon it was sized on (F6, #180).

    Shared by :meth:`AlphaDiscovery.run` and
    :class:`~forgedge.calibration.FastRotationNull` so the two always purge
    the same rows (#300: the fast null used to keep the session's narrower
    purge on enriched horizons).
    """
    horizons = list(cfg.horizon_grid)
    if cfg.fixed_target is not None and cfg.fixed_target.horizon not in horizons:
        horizons = sorted(set(horizons) | {cfg.fixed_target.horizon})
    n = int(n_bars)
    # The split does not depend on the horizon set (TimeBudget only uses
    # horizons for the purge width), so it can seed the enrichment cap.
    split_prov = (
        time_budget.split
        if time_budget is not None
        else min(max(int(round(n * cfg.train_ratio)), 0), n)
    )
    all_h, extras = enriched_horizons(cands, cfg, split_prov, base=horizons)
    budget = time_budget or TimeBudget.build(
        n_bars=n,
        train_ratio=cfg.train_ratio,
        horizon_bars=max(all_h),
        embargo_bars=cfg.embargo_bars,
    )
    # Per-event horizon enrichment can reach past the configured grid, and
    # the purge exists to remove exactly the rows whose forward window
    # crosses the split.  A budget handed down from the session is sized on
    # the grid, so widen it here rather than purge less than the horizon
    # actually scanned — narrowing is never the safe direction (F6, #180).
    # The split is untouched: one axis, a purge that covers it.
    if max(all_h) > budget.horizon_bars and budget.purge_bars > 0:
        budget = replace(
            budget,
            horizon_bars=max(all_h),
            purge_bars=max(budget.purge_bars, max(all_h)),
        )
    return horizons, all_h, extras, budget


def purged_forward_returns(
    close: pd.Series, all_h: List[int], budget: TimeBudget
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Simple and log forward returns over ``all_h``, purged at the split.

    An IS bar whose ``h``-bar forward window crosses the split is scored on
    OOS prices — a mechanical look-ahead.  Those rows are set to NaN per
    horizon so every downstream measure excludes them; OOS rows (``≥ split``)
    are untouched.
    """
    fwd = forward_returns(close, all_h)
    logfwd = forward_log_returns(close, all_h)
    for j, h in enumerate(all_h):
        lo, hi = budget.purge_slice(h)
        if hi > lo:
            fwd.iloc[lo:hi, j] = np.nan
            logfwd.iloc[lo:hi, j] = np.nan
    return fwd, logfwd


class AlphaDiscovery:
    """FORGE Alpha Discovery module (Modulo 2).

    Parameters
    ----------
    kpi_table : pd.DataFrame
        The KPI table that produced the candidates.  In the sequential FORGE
        flow this is Event Discovery's post-pipeline table (``ed.df``): it
        carries the Market Context ``regime`` column *and* every derived
        feature column, so Alpha Discovery recomputes nothing — it only reads.
        Any table with the same native columns also works (missing derived
        features are then replayed deterministically from the candidates'
        stored parameters).  Must carry a datetime column (default
        ``open_dt``) or a DatetimeIndex.
    event_candidates : list[EventCandidate]
        Output of ``EventDiscovery.run()``.  Each candidate is evaluated as an
        activation function on the observed candles — events are re-evaluated,
        never re-derived (the cached ``event_series`` is reused verbatim only
        when the candle set is identical).  See :meth:`_event_series`.
    config : AlphaConfig, optional
        Horizon grid, IS/OOS split and gates.  Defaults derive the target
        over horizons 1–48 bars with a 70/30 temporal split.
    time_budget : TimeBudget, optional
        The session's temporal axis (see :mod:`forgedge.timebudget`).  When
        given it overrides ``config.train_ratio`` for the IS/OOS split and
        sets the purge / embargo widths.  When omitted (standalone use) a
        budget is built from the config: split at ``train_ratio``, purge =
        ``max(horizon_grid)`` (the rows whose forward window crosses the
        split), embargo = ``config.embargo_bars``.  Pass
        ``TimeBudget.build(..., purge_bars=0)`` to disable purging.
    rotation_cache : RotationNullCache, optional
        Session cache of derived targets (issue #300).  A candidate whose
        in-sample activation mask, horizon set, purge and derivation
        parameters match an entry is served from it instead of re-running the
        rotation-null FFT — results are identical.  ``forge()`` shares one
        between the two composition passes.  ``None`` (default): no reuse.
    search_null : SearchNullAccumulator, optional
        When given, the per-shift search statistic of every candidate
        (``max_h |z[k, h]|``, the quantity
        :class:`~forgedge.calibration.FastRotationNull` maximises) is folded
        into it during the run, from the matrix the rotation null already
        computes — so the fast search-level null needs no separate FFT pass.
        A seeded accumulator (``SearchNullAccumulator.seeded()``) must cover
        only candidates this run also evaluates; otherwise it is marked
        ``valid=False``.
    """

    def __init__(
        self,
        kpi_table: pd.DataFrame,
        event_candidates: List[EventCandidate],
        config: Optional[AlphaConfig] = None,
        time_budget: Optional["TimeBudget"] = None,
        rotation_cache: Optional[RotationNullCache] = None,
        search_null: Optional[SearchNullAccumulator] = None,
    ):
        self.config = resolve_config(config or AlphaConfig(), "alpha")
        self.event_candidates = list(event_candidates)
        self.time_budget = time_budget
        self.rotation_cache = rotation_cache
        self.search_null = search_null

        self._frame = self._prepare_frame(kpi_table)
        self._contracts: Optional[List[AlphaContract]] = None
        self._mismatch_warned = False
        self._budget: Optional["TimeBudget"] = None  # effective, set by run()

        # Populated by run().
        self.market_structure: Optional[MarketStructure] = None
        self.split_idx: Optional[int] = None
        self.n_return_tests: int = 0  # Σ per-candidate horizon-grid sizes
        self.n_prescreened: int = 0   # candidates discarded by prescreen_min_t

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self) -> List[AlphaContract]:
        """Evaluate every candidate and return one contract each.

        Returns the **full** list.  All directed contracts have status
        ``HYPOTHESIS`` and ``promoted=True``; undetermined-direction contracts
        are ``REJECTED``.  Use :meth:`promoted_contracts` for the directed
        subset handed to Rule Discovery, and :attr:`AlphaContract.alpha_score`
        for the A–D grade.
        """
        cfg = self.config
        close = self._frame[cfg.close_col].astype(float)
        n = len(close)

        # ── Horizon grid, per-event enrichment, effective budget ─────────
        # (fixed-target mode adds the user's horizon to the base grid so every
        # downstream measure can be read at it).
        horizons, all_h, extras, budget = resolve_search_axis(
            self.event_candidates, cfg, n, self.time_budget
        )
        self.n_return_tests = len(self.event_candidates) * len(horizons) + sum(
            len(v) for v in extras.values()
        )
        self._budget = budget
        split = budget.split
        self.split_idx = split

        # Direction/horizon derivation runs in log-space: the excess log-return
        # Δ_h = μ_cond_h − μ_base_h is what carries the signal, robust to the
        # extreme outliers of crypto forward returns.  Purged at the split, so
        # every downstream measure (Δ/z, IC, event stats, market structure)
        # excludes the boundary-crossing IS rows.
        fwd, logfwd = purged_forward_returns(close, all_h, budget)

        F = fwd.to_numpy()  # n × k, simple, long convention (IC, MFE, binary)
        L = logfwd.to_numpy()  # n × k, log, long convention

        # In-sample arrays for the vectorised horizon scan, in log-space.
        # ``valid_is`` is the validity mask shared by every measure (a bar is
        # valid at horizon h when both the simple and log forward return are
        # finite — they share the same off-the-end / non-positive close gaps).
        F_is = F[:split]
        L_is = L[:split]
        valid_is = np.isfinite(F_is) & np.isfinite(L_is)
        L0 = np.where(valid_is, L_is, 0.0)
        cnt_t = valid_is.sum(axis=0).astype(float)
        sum_t = L0.sum(axis=0)

        # Step 2 — interpretive context, on the in-sample window only.
        med_h = horizons[len(horizons) // 2]
        self.market_structure = analyse_market_structure(
            close.iloc[:split], fwd[med_h].iloc[:split]
        )

        regime = self._regime_series()
        regime_is = regime.iloc[:split] if regime is not None else None
        ic_window = self._rolling_ic_window()

        # Per-run caches keyed on shared inputs: many candidates share the
        # same underlying feature and derived horizon.
        ic_cache: Dict[Tuple[str, int], ICResult] = {}
        regime_ic_cache: Dict[Tuple[str, int, str], Tuple[float, float, int]] = {}
        fwd_ext_cache: Dict[Tuple[int, str], pd.Series] = {}

        # ── Rotation-null reuse (issue #300) ─────────────────────────────
        cache = self.rotation_cache
        acc = self.search_null
        close_is_arr = close.iloc[:split].to_numpy()
        axis = (int(n), int(split), int(budget.purge_bars))
        if cache is not None:
            cache.bind(RotationNullCache.context_of(close_is_arr, n, split))
        if acc is not None:
            if acc.axis is not None and acc.axis != axis:
                # A seed computed on another axis (e.g. a wider purge in this
                # pass) is not this pass's statistic: drop it, and recompute
                # every candidate's contribution below.
                acc.reset()
            acc.axis = axis
        derive_params = (
            repr(cfg.fixed_target),
            bool(cfg.fixed_target_diagnostic) if cfg.fixed_target is not None else None,
            cfg.mfe_quantile, cfg.mfe_floor, cfg.thresholds.fdr_q,
            cfg.thresholds.min_direction_t,
            cfg.thresholds.require_significant_direction, cfg.target_mode,
            cfg.trend_sma_mult, cfg.thresholds.auc_max_p,
            cfg.thresholds.rho_momentum_threshold,
        )
        purge_by_h = {h: budget.purge_slice(h) for h in all_h}
        seen_keys = set()

        # ── Experimental pre-screen (#312, off by default) ────────────────
        prescreen_t = cfg.prescreen_min_t
        self.n_prescreened = 0

        # ── Per-candidate derivation + measurement ───────────────────────
        base_idx = [all_h.index(h) for h in horizons]
        measured = []
        for cand in self.event_candidates:
            event = self._event_series(cand)
            active = event.fillna(0).astype(bool).to_numpy()
            comp0 = cand.components[0]

            # This candidate's horizon set: the base grid plus its enriched
            # horizons (union — the base grid is never restricted).
            cand_extra = extras.get(cand.event_id)
            if cand_extra:
                cand_hs = sorted(set(horizons) | set(cand_extra))
                idx = [all_h.index(h) for h in cand_hs]
            else:
                cand_hs = horizons
                idx = base_idx
            if len(all_h) == len(horizons):
                v_c, l_c, cnt_c, sum_c = valid_is, L0, cnt_t, sum_t
            else:
                v_c, l_c = valid_is[:, idx], L0[:, idx]
                cnt_c, sum_c = cnt_t[idx], sum_t[idx]

            active_is = active[:split]
            if prescreen_t is not None:
                max_t, t_int = self._prescreen_stats(
                    active_is, v_c, l_c, cnt_c, sum_c, cand_hs,
                )
                best_t = max(max_t, t_int)
                if best_t < prescreen_t or best_t == 0.0:
                    # Discarded before the FFT: a lightweight REJECTED
                    # contract, no measurement, no search-null contribution.
                    self.n_prescreened += 1
                    measured.append((cand, None, (max_t, t_int), None, None, None))
                    continue

            key = None
            if cache is not None or acc is not None:
                key = RotationNullCache.key(
                    active_is, cand_hs, tuple(purge_by_h[h] for h in cand_hs),
                    derive_params,
                )
                seen_keys.add(key)

            # Served from the cache only when this pass's search statistic
            # already holds the candidate's (identical) contribution.
            derived = None
            if cache is not None and (acc is None or key in acc.covered):
                derived = cache.get(key)

            if derived is None:
                scores: List[np.ndarray] = []
                sink = scores.append if acc is not None else None
                if cfg.fixed_target is not None:
                    derived = self._fixed_target(
                        cfg.fixed_target, active_is, v_c, l_c, cnt_c, sum_c,
                        cand_hs, close_is_arr, cfg, search_sink=sink,
                    )
                else:
                    derived = self._derive_target(
                        active_is, v_c, l_c, cnt_c, sum_c, cand_hs,
                        close_is_arr, cfg.mfe_quantile, cfg.mfe_floor,
                        fdr_q=cfg.thresholds.fdr_q,
                        min_direction_t=cfg.thresholds.min_direction_t,
                        require_significant=cfg.thresholds.require_significant_direction,
                        target_mode=cfg.target_mode,
                        trend_sma_mult=cfg.trend_sma_mult,
                        auc_max_p=cfg.thresholds.auc_max_p,
                        rho_momentum_threshold=cfg.thresholds.rho_momentum_threshold,
                        search_sink=sink,
                    )
                if cache is not None:
                    cache.put(key, derived)
                if acc is not None:
                    if not scores and split >= 4:
                        # Fixed target without the diagnostic derivation: no
                        # rotation null ran, but the search null still needs
                        # this candidate's per-shift statistic.
                        with np.errstate(divide="ignore", invalid="ignore"):
                            mu_base_c = np.where(
                                cnt_c > 0, sum_c / np.maximum(cnt_c, 1), np.nan
                            )
                        scores.append(self._rotation_search_score(
                            active_is, v_c, l_c, mu_base_c,
                        ))
                    if scores:
                        acc.add(key, scores[0], bool(active_is.any()))
            h_star = derived.holding_period_h
            j_star = all_h.index(h_star)

            feature = self._feature_series(comp0).astype(float)
            ic_res = self._measure_ic_cached(
                ic_cache, feature.iloc[:split], fwd[h_star].iloc[:split],
                comp0.source_feature, h_star, ic_window,
            )

            target_binary, base_rate_is = self._binary_target_cached(
                fwd_ext_cache, close, derived, split, cfg.target_mode,
                cfg.trend_sma_mult,
            )

            ev_stats = self._measure_event(
                active[:split], F[:split, j_star], target_binary,
                base_rate_is, derived, is_window=True, split=split,
            )
            regime_res = self._measure_regimes(
                regime_ic_cache, active[:split],
                feature.iloc[:split], fwd[h_star].iloc[:split],
                target_binary.iloc[:split] if target_binary is not None else None,
                regime_is, comp0.source_feature, h_star,
            )
            oos_res = self._validate_oos(
                active, L[:, j_star], target_binary, derived, budget.oos_start, n
            )
            measured.append((cand, derived, ic_res, ev_stats, regime_res, oos_res))

        if acc is not None and not acc.seed_keys <= seen_keys:
            # The seed counts candidates this pass never evaluated: its max is
            # not this pool's statistic.
            logger.warning(
                "AlphaDiscovery: search-null seed covers %d candidate(s) "
                "absent from this pool; marking it invalid",
                len(acc.seed_keys - seen_keys),
            )
            acc.valid = False

        # ── Multiple-testing control across all candidates (Section 13) ──
        # A pre-screened candidate stays in the BH denominator with p = 1, so
        # the screen never makes the cross-candidate correction more lenient.
        p_values = [m[3].p_value if m[1] is not None else 1.0 for m in measured]
        fdr_mask = stats.benjamini_hochberg(p_values, cfg.thresholds.fdr_q)

        # ── Compile contracts ────────────────────────────────────────────
        contracts: List[AlphaContract] = []
        for idx, ((cand, derived, ic_res, ev_stats, regime_res, oos_res), fdr_ok) in (
            enumerate(zip(measured, fdr_mask))
        ):
            if derived is None:
                contracts.append(self._prescreened_contract(idx, cand, *ic_res))
                continue
            score = self._score(ic_res, ev_stats, regime_res, derived, oos_res)
            contract = self._build_contract(
                idx, cand, derived, ic_res, ev_stats, regime_res, oos_res,
                score, bool(fdr_ok),
            )
            contracts.append(contract)

        self._contracts = contracts
        return contracts

    def promoted_contracts(
        self, min_lift: Optional[float] = None
    ) -> List[AlphaContract]:
        """Return only the contracts that cleared every gate (``HYPOTHESIS``).

        Parameters
        ----------
        min_lift : float, optional
            When set, further filters to contracts whose IS lift
            (``event_stats.lift``) is >= *min_lift*.  Useful values:
            ``0.0`` for strictly positive lift, ``0.05`` for the sweep preset.
            ``None`` (default) applies no additional lift filter.
        """
        if self._contracts is None:
            raise RuntimeError("Call run() before promoted_contracts().")
        contracts = [c for c in self._contracts if c.promoted]
        if min_lift is not None:
            contracts = [
                c for c in contracts
                if np.isfinite(c.event_stats.lift) and c.event_stats.lift >= min_lift
            ]
        return contracts

    def summary(self) -> pd.DataFrame:
        """Flat, sortable summary of every evaluated candidate.

        Sorted by composite score (descending) so the strongest candidates are
        at the top.  Returns an empty, correctly-typed frame when there were no
        candidates.
        """
        if self._contracts is None:
            raise RuntimeError("Call run() before summary().")
        _cols = [
            "alpha_id", "status", "promoted", "event_candidate_id", "expression",
            "pattern_family", "holding_period_h", "sell_pct", "direction",
            "mean_advantage", "feature", "ic", "ic_p_value", "ic_admitted",
            "rolling_ic_stable", "n_activations", "win_rate", "base_rate", "lift",
            "fwd_return_mean", "cohens_d", "t_stat", "p_value", "fdr_promoted",
            "oos_passed", "oos_p_value", "oos_lift",
            "regime_dependency", "regime_breadth", "composite_score", "grade",
            "rejection_reasons", "diagnostics",
            "nature", "horizon_at_boundary", "promotion_route",
        ]
        if not self._contracts:
            return pd.DataFrame(columns=_cols)
        df = pd.DataFrame([c.to_dict() for c in self._contracts])
        return df.sort_values("composite_score", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Step 1 — per-event target derivation (in-sample)
    # ------------------------------------------------------------------

    @staticmethod
    def _derive_target(
        active_is: np.ndarray,
        valid_is: np.ndarray,
        L0: np.ndarray,
        cnt_t: np.ndarray,
        sum_t: np.ndarray,
        horizons: List[int],
        close_is: Optional[np.ndarray] = None,
        mfe_quantile: float = 0.5,
        mfe_floor: float = 0.005,
        fdr_q: float = 0.10,
        min_direction_t: float = 0.0,
        require_significant: bool = True,
        target_mode: str = "abs",
        trend_sma_mult: float = 2.0,
        auc_max_p: float = 0.10,
        rho_momentum_threshold: float = 0.5,
        search_sink=None,
    ) -> DerivedTarget:
        """Scan the horizon grid and derive ``(h*, sell_pct*, direction*)``.

        The signal lives in the **excess log-return**
        ``Δ_h = μ_cond_h − μ_base_h`` — the mean active-bar log-return minus the
        *unconditional* baseline over all valid bars.  Subtracting the baseline
        strips the asset's drift, so the direction reflects the event's own edge
        rather than the prevailing trend (``sign(Δ_h)`` — never imposed).

        ``h*`` maximises ``|z_h|``, the excess standardised by a **circular-
        rotation null** (see :meth:`_rotation_null`).  A naive
        ``T_h = Δ_h / (σ_cond / √n)`` treats the overlapping forward-return
        windows as independent: its denominator shrinks with the horizon, so for
        a *clustered* event (activations in runs — the common case) ``|T_h|`` is
        inflated on long horizons and ``h*`` pins to the long edge of the grid
        even with no real edge.  Standardising by a null that re-uses the
        event's own activation pattern (rotated against the returns) removes
        that bias.

        The rotation null yields ``p_value_by_h``; Benjamini-Hochberg at
        ``fdr_q`` yields ``h_sig`` and the ``statistically_weak`` flag (``h*``
        outside ``h_sig``).  ``h*`` is chosen on ``|z_h|`` over the whole grid
        for the ``"z_score"``/``"both"`` promotion routes below.

        Idea B/C (docs/analysis/ranged_tpm_and_market_alignment_proposal.md
        §3-§4) run alongside this unchanged derivation, not instead of it:

        * **Stage (a)** (:meth:`_auc_significance`) tests whether the excess
          profile is distinguishable from the rotation null *integrated over
          the whole grid* — a candidate can clear this test even when no
          single horizon clears Benjamini-Hochberg (``h_sig=()``).
        * **``promotion_route`` OR-strengthening**: a direction is assigned
          when *either* a horizon clears BH (as before) *or* stage (a) does —
          this is the only change to ``undetermined`` below. On the
          ``"auc"``-only route, ``h*`` comes from :meth:`_h_star_elbow`
          instead of ``argmax|z_h|``, which is unstable on the flat, diffuse
          profile that route's candidates have by construction.
        * **Stage (b)** (``nature``), only when stage (a) is significant:
          the sign of the *slope* of the per-bar rate profile along the grid
          — momentum-aligned/mean-reversion-aligned/idiosyncratic.
        * **``horizon_at_boundary``** (idea C): is ``h*`` pinned to the edge
          of the tested grid for a reason that survives scrutiny (still
          climbing) rather than pure noise?  Computed via
          :meth:`_grid_boundary_state` on the ``"z_score"``/``"both"`` routes,
          or read directly off :meth:`_h_star_elbow`'s own boundary flag on
          the ``"auc"`` route — the same question, answered two ways
          depending on which test promoted the candidate (§4.5).

        None of this touches ``advantage_by_h``/``t_stat_by_h``/``score_by_h``/
        ``p_value_by_h``/``h_sig``/``statistically_weak`` — those still
        describe the ``argmax|z_h|`` profile exactly as before, regardless of
        which route ultimately assigned the direction.

        ``sell_pct`` is the ``mfe_quantile``-quantile of the Maximum Favorable
        Excursion at ``h*`` across active IS bars.  ``direction`` is
        ``"undetermined"`` when no horizon yields a finite ``Δ_h``, when
        ``|z_h*| < min_direction_t``, or when neither promotion route clears
        its significance test.

        ``search_sink`` (optional callable) receives the candidate's per-shift
        search statistic — see :meth:`_rotation_null`.
        """
        m_f = active_is.astype(float)
        cnt_a = m_f @ valid_is                 # active bars valid at each horizon
        sum_a = m_f @ L0                       # Σ log-return over active bars

        with np.errstate(divide="ignore", invalid="ignore"):
            mu_cond = np.where(cnt_a > 0, sum_a / np.maximum(cnt_a, 1), np.nan)
            mu_base = np.where(cnt_t > 0, sum_t / np.maximum(cnt_t, 1), np.nan)
            delta = mu_cond - mu_base          # Δ_h — excess log-return (signed)

        # Circular-rotation null: z_h = Δ_h / σ_null,h and the two-sided p-value.
        z, p_rot, null = AlphaDiscovery._rotation_null(
            active_is, valid_is, L0, mu_base, delta, search_sink=search_sink,
        )
        usable = (cnt_a >= 2) & np.isfinite(delta) & np.isfinite(z)
        z = np.where(usable, z, np.nan)
        p_rot = np.where(usable, p_rot, np.nan)
        score = np.abs(z)                       # h* = argmax |z_h|

        sig_mask = stats.benjamini_hochberg(p_rot, fdr_q)
        h_sig = tuple(int(horizons[j]) for j in range(len(horizons)) if sig_mask[j])

        advantage_by_h = {h: float(delta[j]) for j, h in enumerate(horizons)}
        t_stat_by_h = {h: float(z[j]) for j, h in enumerate(horizons)}
        score_by_h = {h: float(score[j]) for j, h in enumerate(horizons)}
        p_value_by_h = {h: float(p_rot[j]) for j, h in enumerate(horizons)}

        # h* on |z_h| over H_sig when non-empty, else over the whole grid (the
        # empty-gate case is surfaced via statistically_weak, not discarded).
        sel = score.copy()
        if sig_mask.any():
            sel = np.where(sig_mask, sel, np.nan)
        if np.isfinite(sel).any():
            j_star = int(np.nanargmax(np.where(np.isfinite(sel), sel, np.nan)))
        elif np.isfinite(score).any():
            j_star = int(np.nanargmax(np.where(np.isfinite(score), score, np.nan)))
        else:
            j_star = 0

        h_star = horizons[j_star]
        statistically_weak = h_star not in h_sig

        adv = delta[j_star]
        z_star = z[j_star]

        # ── Idea B stage (a): AUC significance test over the whole grid ────
        h_arr_all = np.asarray(horizons, dtype=float)
        finite_mask = np.isfinite(delta)
        auc_delta = float("nan")
        p_auc = float("nan")
        h_f = delta_f = None
        if int(finite_mask.sum()) >= 2:
            h_f = h_arr_all[finite_mask]
            delta_f = delta[finite_mask]
            null_f = null[:, finite_mask]
            auc_delta, p_auc = AlphaDiscovery._auc_significance(h_f, delta_f, null_f)
        auc_significant = bool(np.isfinite(p_auc) and p_auc < auc_max_p)

        # ── Idea B stage (b): momentum/mean-reversion/idiosyncratic label ──
        # Only meaningful once stage (a) has found a distinguishable edge;
        # independent of which route (if any) ends up assigning a direction.
        nature = "non_significativo"
        rho = float("nan")
        if auc_significant:
            sign_auc = 1.0 if auc_delta >= 0 else -1.0
            rho, _ = stats.spearmanr(h_f, sign_auc * (delta_f / h_f))
            if np.isfinite(rho) and rho > rho_momentum_threshold:
                nature = "momentum-aligned"
            elif np.isfinite(rho) and rho < -rho_momentum_threshold:
                nature = "mean-reversion-aligned"
            else:
                nature = "idiosyncratic"

        undetermined = (
            not np.isfinite(adv) or adv == 0.0
            or not np.isfinite(z_star) or abs(z_star) < min_direction_t
            # No BH-significant horizon *and* no AUC-significant edge either:
            # the excess is indistinguishable from the rotation null by both
            # tests, so argmax|z| would assign a direction off a coin-flip
            # (often the drift-driven long edge of the grid). OR-strengthened
            # (docs/analysis/...md §3.9): a candidate the BH gate alone would
            # leave undetermined is still promoted when stage (a) is
            # significant on its own.
            or (require_significant and statistically_weak and not auc_significant)
        )
        if undetermined:
            return DerivedTarget(
                holding_period_h=h_star,
                sell_pct=float("nan"),
                direction="undetermined",
                mean_advantage=float("nan"),
                advantage_by_h=advantage_by_h,
                t_stat_by_h=t_stat_by_h,
                score_by_h=score_by_h,
                p_value_by_h=p_value_by_h,
                h_sig=h_sig,
                statistically_weak=statistically_weak,
                nature=nature,
                p_auc=float(p_auc),
                rho=float(rho),
            )

        # ── promotion_route + route-specific h*/direction/boundary ─────────
        # Purely a function of which significance test(s) actually found an
        # edge -- independent of `require_significant`, which only controls
        # whether the *lack* of one gates `direction`. With
        # `require_significant=False` a candidate can still be promoted with
        # neither test clearing (the legacy non-blocking behaviour): that
        # case is real and gets `promotion_route=None`, not a route that
        # didn't actually apply.
        if not statistically_weak:
            promotion_route = "both" if auc_significant else "z_score"
        elif auc_significant:
            promotion_route = "auc"
        else:
            promotion_route = None

        if promotion_route == "auc":
            # h* would be unstable from argmax|z_h| on this route's flat,
            # diffuse profile (§3.9), so it comes from the elbow rule instead.
            sign_auc = 1.0 if auc_delta >= 0 else -1.0
            h_final, horizon_at_boundary = AlphaDiscovery._h_star_elbow(
                h_f, delta_f, sign_auc,
            )
            adv_final = delta[horizons.index(h_final)]
            if not np.isfinite(adv_final) or adv_final == 0.0:
                # Defensive fallback (not observed in validation, docs
                # §3.9): the elbow-chosen horizon has no usable excess of its
                # own even though the integrated profile does -- fall back to
                # the same h* the "z_score" route would have used.
                h_final, adv_final = h_star, adv
                horizon_at_boundary = (
                    AlphaDiscovery._grid_boundary_state(score_by_h, h_final) != "interno"
                )
        else:
            # "z_score", "both", or None (legacy `require_significant=False`
            # permissive mode): h* stays argmax|z_h*|, unchanged from today.
            h_final, adv_final = h_star, adv
            horizon_at_boundary = (
                AlphaDiscovery._grid_boundary_state(score_by_h, h_final) != "interno"
            )

        direction = "long" if adv_final > 0 else "short"
        sell_pct = (
            AlphaDiscovery._compute_mfe_quantile(
                close_is, active_is, h_final, direction, mfe_quantile, mfe_floor,
                target_mode, trend_sma_mult,
            )
            if close_is is not None
            else max(float(abs(adv_final)), mfe_floor)
        )

        return DerivedTarget(
            holding_period_h=h_final,
            sell_pct=sell_pct,
            direction=direction,
            mean_advantage=float(adv_final),
            advantage_by_h=advantage_by_h,
            t_stat_by_h=t_stat_by_h,
            score_by_h=score_by_h,
            p_value_by_h=p_value_by_h,
            h_sig=h_sig,
            statistically_weak=statistically_weak,
            nature=nature,
            horizon_at_boundary=horizon_at_boundary,
            promotion_route=promotion_route,
            p_auc=float(p_auc),
            rho=float(rho),
        )

    @staticmethod
    def _fixed_target(
        ft: TargetConfig,
        active_is: np.ndarray,
        valid_is: np.ndarray,
        L0: np.ndarray,
        cnt_t: np.ndarray,
        sum_t: np.ndarray,
        horizons: List[int],
        close_is: np.ndarray,
        cfg: AlphaConfig,
        search_sink=None,
    ) -> DerivedTarget:
        """Build a ``DerivedTarget`` from a **user-specified** target, skipping
        the per-event derivation (issue #99).

        ``(holding_period_h, sell_pct, direction)`` come straight from ``ft``;
        ``mean_advantage`` is ``nan`` (not a derived quantity).  When
        ``cfg.fixed_target_diagnostic`` is set, the standard derivation is run in
        **read-only** mode to fill the per-horizon profile and the
        ``data_derived_*`` convergence fields, and ``statistically_weak`` is set
        from whether the *user's* horizon clears Benjamini-Hochberg.  The
        direction is never overwritten, so a fixed-target contract is never
        ``"undetermined"``.
        """
        base = dict(
            holding_period_h=ft.horizon,
            sell_pct=ft.min_return,
            direction=ft.side,
            mean_advantage=float("nan"),
            fixed_target=True,
        )
        if not cfg.fixed_target_diagnostic:
            return DerivedTarget(**base)

        diag = AlphaDiscovery._derive_target(
            active_is, valid_is, L0, cnt_t, sum_t, horizons, close_is,
            cfg.mfe_quantile, cfg.mfe_floor, fdr_q=cfg.thresholds.fdr_q,
            min_direction_t=cfg.thresholds.min_direction_t,
            require_significant=cfg.thresholds.require_significant_direction,
            target_mode=cfg.target_mode,
            trend_sma_mult=cfg.trend_sma_mult,
            auc_max_p=cfg.thresholds.auc_max_p,
            rho_momentum_threshold=cfg.thresholds.rho_momentum_threshold,
            search_sink=search_sink,
        )
        return replace(
            diag,
            **base,
            statistically_weak=ft.horizon not in diag.h_sig,
            data_derived_horizon_h=diag.holding_period_h,
            data_derived_sell_pct=diag.sell_pct,
        )

    @staticmethod
    def _prescreen_stats(
        active_is: np.ndarray,
        valid_is: np.ndarray,
        L0: np.ndarray,
        cnt_t: np.ndarray,
        sum_t: np.ndarray,
        horizons: List[int],
    ) -> Tuple[float, float]:
        """Inexpensive analytic statistics for the pre-screen (#312).

        Returns ``(max_h |T_h|, |T_int|)``:

        * ``T_h = Δ_h / (σ_cond,h / √n_h)`` — the excess log-return over the
          active∩valid bars divided by its naive standard error.  It treats
          overlapping forward windows as independent, so on clustered events
          it is *typically* larger than the rotation-null ``|z_h|`` M2 uses
          (median ratio ≈ 1.1 on the reference data) — but not always (down
          to ≈ 0.5×): a heuristic, not a bound.
        * ``T_int`` — the same construction for the integrated per-bar rate
          ``Σ_h (w_h / h) Δ_h`` that the AUC route
          (:meth:`_auc_significance`) tests, over the horizons with a finite
          ``Δ_h``; its standard error is that of the per-bar weighted sum
          over the active bars valid at all of them.

        A horizon with fewer than two active∩valid bars (no usable ``z_h`` in
        M2 either) contributes ``0`` to ``max_h |T_h|``; a zero standard error
        with a non-zero excess gives ``inf`` (kept), and so does an integrated
        profile with too few bars for an analytic scale (the AUC route may
        still test it).
        """
        a = np.asarray(active_is, dtype=bool)
        La = L0[a]
        Va = valid_is[a]
        cnt = Va.sum(axis=0).astype(float)
        s1 = La.sum(axis=0)
        s2 = (La * La).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu_base = np.where(cnt_t > 0, sum_t / np.maximum(cnt_t, 1), np.nan)
            mean = np.where(cnt > 0, s1 / np.maximum(cnt, 1), np.nan)
            delta = mean - mu_base
            var = np.maximum((s2 - cnt * mean * mean) / (cnt - 1.0), 0.0)
            se = np.sqrt(var / cnt)
            t = np.where(cnt >= 2, delta / se, np.nan)
        t = np.where(np.isnan(t), 0.0, np.abs(t))
        max_t = float(t.max()) if t.size else 0.0

        t_int = 0.0
        finite = np.isfinite(delta)
        if int(finite.sum()) >= 2:
            h_f = np.asarray(horizons, dtype=float)[finite]
            c = AlphaDiscovery._trapz_weights(h_f) / h_f
            num = float((c * delta[finite]).sum())
            rows = Va[:, finite].all(axis=1)
            n_i = int(rows.sum())
            if n_i >= 2:
                y = La[rows][:, finite] @ c
                sd = float(np.std(y, ddof=1))
                if sd > 0:
                    t_int = abs(num) / (sd / math.sqrt(n_i))
                elif num != 0.0:
                    t_int = float("inf")
            elif num != 0.0:
                # Too few bars valid at every horizon for an analytic scale:
                # keep (the AUC test may still find the profile significant).
                t_int = float("inf")
        return max_t, t_int

    def _prescreened_contract(
        self, idx: int, cand: EventCandidate, max_t: float, t_int: float
    ) -> AlphaContract:
        """Lightweight ``REJECTED`` contract for a pre-screened candidate.

        No measurement ran: statistics are ``nan``, the grade is empty (so
        grade-guided composition never pairs it), and the reason names the
        screen and its statistics.
        """
        cfg = self.config
        nan = float("nan")
        h0 = int(cfg.horizon_grid[0]) if cfg.horizon_grid else 1
        derived = DerivedTarget(
            holding_period_h=h0, sell_pct=nan, direction="undetermined",
            mean_advantage=nan,
        )
        comp0 = cand.components[0]
        ic = ICResult(feature=comp0.source_feature, ic=nan, p_value=nan, n=0)
        ev = EventStats(
            n_activations=0, win_rate=nan, base_rate=nan, lift=nan,
            fwd_return_mean=nan, cohens_d=nan, t_stat=nan, p_value=nan,
        )
        regime = RegimeAnalysis(
            per_regime=[], dependency_type="unknown", active_regimes=[],
            weak_regimes=[], regime_breadth=0.0,
        )
        score = AlphaScore(
            ic_magnitude=nan, lift=nan, cohens_d=nan, regime_breadth=0.0,
            composite_score=nan, grade="",
        )
        return AlphaContract(
            alpha_id=self._alpha_id(idx),
            version="1.0",
            discovery_date=self._discovery_date(),
            status="REJECTED",
            asset=cfg.asset,
            exchange=cfg.exchange,
            timeframe=cfg.timeframe,
            direction="undetermined",
            fee_per_side=cfg.fee_per_side,
            event_candidate_id=cand.event_id,
            event_expression=cand.expression,
            pattern_family=self._pattern_family(self.market_structure),
            derived_target=derived,
            base_rate=nan,
            underlying_feature=ic,
            event_stats=ev,
            market_structure=self.market_structure,
            regime_analysis=regime,
            alpha_score=score,
            oos_validation=None,
            promoted=False,
            rejection_reasons=[
                f"pre-screened (max|T_h|={max_t:.3f}, |T_int|={t_int:.3f} "
                f"< prescreen_min_t={cfg.prescreen_min_t})"
            ],
            diagnostics=[],
            fdr_promoted=False,
            dominant_window=cand.dominant_window(),
            prescreened=True,
        )

    @staticmethod
    def _rotation_null(
        active_is: np.ndarray,
        valid_is: np.ndarray,
        L0: np.ndarray,
        mu_base: np.ndarray,
        delta: np.ndarray,
        search_sink=None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Circular-rotation null for the excess log-return, per horizon.

        Every non-trivial circular shift ``k`` of the event mask is a draw under
        the null "the event timing is unrelated to the returns": the rotated
        mask keeps the event's exact activation *clustering* (so overlapping
        forward windows are reproduced) while decoupling it from the returns.
        For each horizon the rotated excess is ``Δ_h^{(k)} = mean(L0 over the
        shifted active∩valid bars) − μ_base``; from the distribution over all
        shifts we read

        * ``σ_null,h`` — its standard deviation, the honest scale for ``z_h =
          Δ_h / σ_null,h`` (autocorrelation-robust: it widens on long horizons
          for clustered events exactly where a naive ``σ / √n`` would not);
        * ``p_h`` — ``(1 + #{|Δ^{(k)}| ≥ |Δ_h|}) / (1 + #shifts)``, a valid
          two-sided permutation p-value.

        All ``n−1`` shifts are evaluated at once via the circular cross-
        correlation (FFT), so the exact test costs ``O(n log n · k)`` — no Monte
        Carlo, no seed.  Returns ``(z, p, null)`` with ``nan`` where a horizon
        has no usable null.  ``null`` is the full ``(n-1, k)`` matrix of
        per-shift excess values (row 0 of the rotation dropped — the identity
        shift, i.e. the observed data) — idea B's stage (a) AUC significance
        test (docs/analysis/ranged_tpm_and_market_alignment_proposal.md §3.3)
        integrates it over the grid instead of reducing it to ``(z, p)`` first,
        so it is returned rather than discarded.

        ``search_sink`` (optional callable, issue #300): when given, it is
        called once with the length-``n`` per-shift search statistic
        ``max_h |z[k, h]|`` (:func:`~forgedge.alpha_discovery.rotation_cache.search_score`)
        read off this same matrix — the per-candidate input of the fast
        search-level rotation null, at no extra FFT.
        """
        n, k = L0.shape
        z = np.full(k, np.nan)
        p = np.full(k, np.nan)
        null = np.empty((max(n - 1, 0), k))
        null.fill(np.nan)
        if n < 4:
            return z, p, null

        boot_delta, den = AlphaDiscovery._rotation_shifts(
            active_is, valid_is, L0, mu_base,
        )
        null = boot_delta[1:]                          # drop the identity shift

        n_valid = np.sum(np.isfinite(null), axis=0).astype(float)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            # An all-NaN column (a horizon with no usable rotation) makes nanstd
            # warn about empty d.o.f.; it correctly yields nan, which we handle.
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(null, axis=0)
            z = np.where((sd > 0) & np.isfinite(delta), delta / sd, np.nan)
            ge = np.nansum(np.abs(null) >= np.abs(delta)[None, :], axis=0)
            p = np.where(n_valid > 0, (1.0 + ge) / (1.0 + n_valid), np.nan)
        if search_sink is not None:
            search_sink(search_score(boot_delta, den, sd))
        return z, p, null

    @staticmethod
    def _rotation_shifts(
        active_is: np.ndarray,
        valid_is: np.ndarray,
        L0: np.ndarray,
        mu_base: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Excess log-return under every circular shift of the event mask.

        Returns ``(boot_delta, den)``, both ``(n, k)``: ``boot_delta[s, j]``
        is the mean of ``L0[:, j]`` over the active∩valid bars of the mask
        shifted by ``s`` minus ``mu_base[j]`` (row 0 = the observed data) and
        ``den[s, j]`` the count of those bars.  One FFT cross-correlation per
        column: ``corr[s, j] = Σ_u af[u] · X[(u+s) mod n, j]``.
        """
        n = L0.shape[0]
        af = active_is.astype(float)
        vf = valid_is.astype(float)
        fa_conj = np.conj(np.fft.rfft(af))
        num = np.fft.irfft(fa_conj[:, None] * np.fft.rfft(L0, axis=0), n=n, axis=0)
        den = np.fft.irfft(fa_conj[:, None] * np.fft.rfft(vf, axis=0), n=n, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu_shift = np.where(den > 0.5, num / np.maximum(den, 1e-9), np.nan)
        return mu_shift - mu_base[None, :], den

    @staticmethod
    def _rotation_search_score(
        active_is: np.ndarray,
        valid_is: np.ndarray,
        L0: np.ndarray,
        mu_base: np.ndarray,
    ) -> np.ndarray:
        """Per-shift search statistic only (no target derivation).

        Used for candidates whose target is not derived (fixed-target mode
        without the diagnostic) but whose contribution the search-level null
        still needs.  Same computation as inside :meth:`_rotation_null`.
        """
        boot, den = AlphaDiscovery._rotation_shifts(active_is, valid_is, L0, mu_base)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(boot[1:], axis=0)
        return search_score(boot, den, sd)

    @staticmethod
    def _trapz_weights(h: np.ndarray) -> np.ndarray:
        """Trapezoidal integration weights over a (possibly non-uniform)
        horizon grid — used by idea B's stage (a) AUC significance test
        (docs/analysis/ranged_tpm_and_market_alignment_proposal.md §3.3).

        Known limitation, documented rather than fixed (§3.7 of the doc): on
        a grid with growing spacing (e.g. ``1, 2, 3, 5, 7, 10``), the middle
        and late points carry more weight than the early ones, so a fast,
        concentrated edge can be diluted relative to a slower, more evenly
        spread one. A single horizon added by per-event enrichment far from
        its neighbours (e.g. ``h=24`` after ``h=12``) can dominate the sum.
        """
        h = np.asarray(h, dtype=float)
        w = np.zeros_like(h)
        if len(h) == 1:
            return np.array([1.0])
        w[0], w[-1] = (h[1] - h[0]) / 2, (h[-1] - h[-2]) / 2
        if len(h) > 2:
            w[1:-1] = (h[2:] - h[:-2]) / 2
        return w

    @staticmethod
    def _auc_significance(
        h_arr: np.ndarray, delta_f: np.ndarray, null_f: np.ndarray,
    ) -> Tuple[float, float]:
        """Idea B stage (a): is the excess-log-return profile distinguishable
        from the rotation null over the *whole* horizon grid, not just at a
        single horizon (docs/analysis/...md §3.3)?

        Integrates the per-bar rate ``Δ_h / h`` — not the raw (cumulated)
        ``Δ_h`` — with trapezoidal weights, and tests it against the same
        quantity computed on every rotation-null shift (reusing
        :meth:`_rotation_null`'s matrix, not a fresh permutation).  Using the
        raw ``Δ_h`` here was tried and found, on real data, to bias both this
        test and the AUC value toward the longest horizon on the grid for any
        edge that is merely persistent, not truly momentum — see §3.4 of the
        doc for the empirical correction.

        Parameters
        ----------
        h_arr : np.ndarray
            Horizons with a finite ``delta``, ascending.
        delta_f : np.ndarray
            ``Δ_h`` at those horizons.
        null_f : np.ndarray
            ``(n_shifts, len(h_arr))`` rotation-null excess matrix, restricted
            to the same horizons.

        Returns
        -------
        (auc, p_auc) : tuple of float
            ``auc`` is the observed weighted sum (a signed rate, per bar).
            ``p_auc`` is ``nan`` when no rotation shift yields a usable value.
        """
        w = AlphaDiscovery._trapz_weights(h_arr)
        rate = delta_f / h_arr
        auc = float((w * rate).sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            rate_null = null_f / h_arr[None, :]
        auc_null = rate_null @ w
        n_valid = int(np.isfinite(auc_null).sum())
        if n_valid == 0:
            return auc, float("nan")
        ge = int(np.nansum(np.abs(auc_null) >= abs(auc)))
        return auc, (1.0 + ge) / (1.0 + n_valid)

    @staticmethod
    def _h_star_elbow(
        h_arr: np.ndarray, delta_f: np.ndarray, sign: float,
    ) -> Tuple[int, bool]:
        """Idea B, ``"auc"`` promotion route (docs/analysis/...md §3.9): choose
        ``h*`` for a candidate with no BH-significant horizon (``h_sig=()``),
        where ``argmax|z_h|`` would pick an all-but-arbitrary point on a
        profile that is, by construction, flat and diffuse.

        Walks the grid from the shortest horizon and stops at the first point
        where the *marginal* per-bar excess in the additional bars — not the
        cumulative rate — stops growing in the AUC's own direction. Two
        refinements (requiring two consecutive non-positive marginals; a
        materiality threshold scaled by the rotation-null's own spread) were
        tried and empirically rejected — both made the rule collapse to the
        grid boundary far more often, for different reasons (see §3.9): the
        raw single-marginal rule below is the one that survived validation.

        Returns
        -------
        (h_star, at_grid_boundary) : tuple of int, bool
            ``at_grid_boundary`` is ``True`` when the marginal never turns
            non-positive within the tested grid (``"boundary_monotone"`` in
            the doc) — this **is** idea C's grid-sufficiency diagnostic for
            this route, not a separate computation (§4.5).
        """
        if len(h_arr) == 1:
            return int(h_arr[0]), True
        marginal = np.empty(len(h_arr))
        marginal[0] = delta_f[0] / h_arr[0]
        marginal[1:] = (delta_f[1:] - delta_f[:-1]) / (h_arr[1:] - h_arr[:-1])
        signed = sign * marginal
        for i in range(len(h_arr)):
            if signed[i] <= 0:
                return (int(h_arr[i - 1]) if i > 0 else int(h_arr[0])), False
        return int(h_arr[-1]), True

    @staticmethod
    def _grid_boundary_state(score_by_h: Dict[int, float], h_star: int) -> str:
        """Idea C (docs/analysis/...md §4.3): is ``h*`` pinned to the edge of
        the tested horizon grid because the underlying ``|z_h|`` is still
        climbing, or because it is a genuine interior peak?  Used for the
        ``"z_score"``/``"both"`` promotion routes, where ``h*`` comes from
        ``argmax|z_h|`` — see :meth:`_h_star_elbow` for the ``"auc"`` route,
        which answers the same question as a side effect of choosing ``h*``.

        The comparison is against the highest horizon with a **finite**
        score, not ``max(horizon_grid)``: a horizon dropped for too few valid
        active bars already has ``score_by_h[h] = nan`` and falls out of the
        ``argmax`` on its own, so comparing against the configured grid would
        misreport a genuine interior peak as "at the boundary".

        Requires two consecutive increases (not one) to call the climbing
        state high-confidence — a single uptick this close to the noise
        floor of the rotation null is not enough evidence on its own.
        """
        horizons_validi = sorted(h for h, s in score_by_h.items() if np.isfinite(s))
        if not horizons_validi or h_star != horizons_validi[-1]:
            return "interno"
        scores = [score_by_h[h] for h in horizons_validi]
        if len(scores) < 3:
            return "bordo_grid_troppo_corta"
        if scores[-1] > scores[-2] > scores[-3]:
            return "bordo_in_salita"
        elif scores[-1] > scores[-2]:
            return "bordo_ambiguo"
        else:
            return "bordo_plateau"

    @staticmethod
    def _compute_mfe_quantile(
        close_is: np.ndarray,
        active_is: np.ndarray,
        h: int,
        direction: str,
        q: float,
        floor: float,
        target_mode: str = "abs",
        trend_sma_mult: float = 2.0,
    ) -> float:
        """``q``-quantile of MFE over active IS bars at horizon ``h``.

        MFE at bar *i* is the best oriented return achievable anywhere in
        ``[i+1 .. i+h]``:
          long:  ``max(close_is[i+1..i+h]) / close_is[i] - 1``
          short: ``1 - min(close_is[i+1..i+h]) / close_is[i]``

        ``sell_pct`` stays in **simple absolute** units in every mode (so Rule
        Discovery is unchanged).  In ``target_mode="proj"`` (long only, with
        enough history) the quantile is taken over the subset of active bars
        whose forward excursion *beat the local trend* — i.e. the PROJ_LOG excess
        is positive — so the take-profit reflects genuine-edge bars rather than
        bars that merely rode the trend.

        Returns ``nan`` when fewer than two qualifying active bars have a
        complete forward window, or when direction is undetermined.
        """
        n = len(close_is)
        max_bars = n - h  # bars with a complete h-bar forward window
        if max_bars <= 0 or direction not in ("long", "short"):
            return float("nan")

        # future[i, k] = close_is[i + 1 + k] for k in 0..h-1
        future = np.stack(
            [close_is[1 + k : max_bars + 1 + k] for k in range(h)], axis=1
        )
        c0 = close_is[:max_bars]
        valid_c0 = (c0 > 0) & np.isfinite(c0)

        if direction == "long":
            extreme = np.nanmax(future, axis=1)
            mfe = np.where(valid_c0, extreme / c0 - 1.0, np.nan)
        else:
            extreme = np.nanmin(future, axis=1)
            mfe = np.where(valid_c0, 1.0 - extreme / c0, np.nan)

        active_mask = active_is[:max_bars] & (mfe > 0) & np.isfinite(mfe)

        # PROJ (long): keep only bars whose forward max outran the local trend,
        # so the take-profit is estimated on genuine-excess bars.  Needs the 3*h
        # warmup; otherwise fall through to the plain ABS quantile.
        if (
            target_mode == "proj" and direction == "long"
            and n >= proj_warmup_bars(h, trend_sma_mult)
        ):
            close_s = pd.Series(close_is)
            fwd_max = close_s.rolling(h, min_periods=h).max().shift(-h)
            log_excess, valid = proj_log_excess(close_s, fwd_max, h, trend_sma_mult)
            excess_pos = (
                valid.to_numpy()[:max_bars]
                & (log_excess.to_numpy()[:max_bars] >= 0.0)
            )
            active_mask = active_mask & excess_pos

        active_mfe = mfe[active_mask]
        if len(active_mfe) < 2:
            return float("nan")

        return max(float(np.quantile(active_mfe, q)), floor)

    def _binary_target_cached(
        self,
        fwd_ext_cache: Dict[Tuple[int, str], pd.Series],
        close: pd.Series,
        derived: DerivedTarget,
        split: int,
        target_mode: str = "abs",
        trend_sma_mult: float = 2.0,
    ) -> Tuple[Optional[pd.Series], float]:
        """Binary target at the derived parameters, with the rolling forward
        extreme (and, for PROJ, the trend log-excess) cached per
        ``(h, direction)`` — ``sell_pct`` varies per candidate but the extreme
        and the trend do not.

        ``target_mode="proj"`` scores the long forward return in excess of the
        local trend (PROJ_LOG); it reverts to ABS for shorts (``logger.debug``)
        and when history is shorter than ``3·h`` (``logger.warning``)."""
        if derived.direction not in ("long", "short") or not np.isfinite(derived.sell_pct):
            return None, float("nan")

        h = derived.holding_period_h
        direction = derived.direction
        key = (h, direction)
        if key not in fwd_ext_cache:
            if direction == "long":
                ext = close.rolling(h, min_periods=h).max().shift(-h)
            else:
                ext = close.rolling(h, min_periods=h).min().shift(-h)
            fwd_ext_cache[key] = ext
        ext = fwd_ext_cache[key]

        # Decide the effective mode (PROJ_LOG only for long, with enough warmup).
        use_proj = target_mode == "proj"
        if use_proj and direction == "short":
            logger.debug(
                "binary target: PROJ requested for a short contract — reverting "
                "to ABS (the bear trend is the alpha to capture, not noise)."
            )
            use_proj = False
        warmup = proj_warmup_bars(h, trend_sma_mult)
        if use_proj and len(close) < warmup:
            logger.warning(
                "binary target: PROJ needs >= %d bars for the trend warmup, "
                "got %d — reverting to ABS for h=%d.", warmup, len(close), h,
            )
            use_proj = False

        if use_proj:
            proj_key = (h, "proj_excess")
            if proj_key not in fwd_ext_cache:
                log_excess, valid = proj_log_excess(close, ext, h, trend_sma_mult)
                fwd_ext_cache[proj_key] = log_excess.where(valid, np.nan)
            log_excess = fwd_ext_cache[proj_key]
            hit = log_excess >= np.log(1.0 + derived.sell_pct)
            target = hit.astype(float).where(log_excess.notna(), np.nan)
        else:
            if direction == "long":
                hit = ext / close - 1.0 >= derived.sell_pct
            else:
                hit = ext / close - 1.0 <= -derived.sell_pct
            target = hit.astype(float).where(ext.notna(), np.nan)

        # Purge: like the forward returns, the binary target of an IS bar
        # whose forward window crosses the split is read off OOS prices.
        if self._budget is not None:
            lo, hi = self._budget.purge_slice(h)
            if hi > lo:
                target.iloc[lo:hi] = np.nan

        base_rate_is = float(target.iloc[:split].mean())
        return target, base_rate_is

    # ------------------------------------------------------------------
    # Step 3 — IC measurement (in-sample, at the derived horizon)
    # ------------------------------------------------------------------

    def _measure_ic_cached(
        self,
        cache: Dict[Tuple[str, int], ICResult],
        feature_is: pd.Series,
        fwd_is: pd.Series,
        feature_name: str,
        h: int,
        ic_window: int,
    ) -> ICResult:
        """Spearman IC of the underlying feature vs the forward return at the
        derived horizon, cached per ``(feature, horizon)`` — candidates that
        share both share the result."""
        key = (feature_name, h)
        if key in cache:
            return cache[key]

        ic, p = stats.spearmanr(feature_is.to_numpy(), fwd_is.to_numpy())
        n = int((feature_is.notna() & fwd_is.notna()).sum())

        stable, roll_mean, sign_consistency = self._rolling_ic_stability(
            feature_is, fwd_is, ic, ic_window
        )

        th = self.config.thresholds
        weak_ic = (not np.isfinite(ic)) or abs(ic) < th.ic_min_abs
        weak_p = (not np.isfinite(p)) or p > th.ic_max_p
        admitted = not (weak_ic and weak_p)

        result = ICResult(
            feature=feature_name,
            ic=float(ic) if np.isfinite(ic) else float("nan"),
            p_value=float(p) if np.isfinite(p) else float("nan"),
            n=n,
            rolling_ic_stable=stable,
            rolling_ic_mean=roll_mean,
            rolling_sign_consistency=sign_consistency,
            admitted=admitted,
        )
        cache[key] = result
        return result

    def _rolling_ic_stability(
        self,
        feature: pd.Series,
        fwd_return: pd.Series,
        overall_ic: float,
        window: int,
    ):
        """Strided rolling IC; returns (stable, mean_ic, sign_consistency).

        A bounded number of evenly-spaced windows (≈20) is evaluated rather
        than every bar, keeping the cost flat regardless of dataset length.
        Stability means the rolling IC keeps the sign of the overall IC in at
        least 70% of windows.
        """
        n = len(feature)
        if not np.isfinite(overall_ic) or overall_ic == 0 or n <= window:
            return None, None, None

        stride = max(1, (n - window) // 20)
        ics = []
        f = feature.to_numpy()
        r = fwd_return.to_numpy()
        for start in range(0, n - window + 1, stride):
            wic, _ = stats.spearmanr(f[start : start + window], r[start : start + window])
            if np.isfinite(wic):
                ics.append(wic)
        if len(ics) < 3:
            return None, None, None

        ics_arr = np.asarray(ics)
        sign_consistency = float(np.mean(np.sign(ics_arr) == np.sign(overall_ic)))
        return bool(sign_consistency >= 0.7), float(ics_arr.mean()), sign_consistency

    # ------------------------------------------------------------------
    # Step 4 — win rate analysis (in-sample, at the derived target)
    # ------------------------------------------------------------------

    def _measure_event(
        self,
        active_is: np.ndarray,
        fwd_is: np.ndarray,
        target_binary: Optional[pd.Series],
        base_rate_is: float,
        derived: DerivedTarget,
        is_window: bool,
        split: int,
    ) -> EventStats:
        """Measure the binary event's predictive power at the derived target.

        Forward returns are *oriented* (sign-flipped for shorts) so that
        "favourable to the trade" is always positive — Cohen's d and the
        one-sided t-test then read the same way for both directions.
        """
        if derived.direction not in ("long", "short") or target_binary is None:
            n_act = int(active_is.sum())
            nan = float("nan")
            return EventStats(n_act, nan, base_rate_is, nan, nan, nan, nan, nan)

        orient = 1.0 if derived.direction == "long" else -1.0
        r = orient * fwd_is

        tgt_is = target_binary.iloc[:split].to_numpy()
        tgt_valid = np.isfinite(tgt_is)

        active_valid = active_is & tgt_valid
        inactive_valid = (~active_is) & tgt_valid

        n_act = int(active_valid.sum())
        wr = float(tgt_is[active_valid].mean()) if n_act else float("nan")
        lift = wr - base_rate_is if np.isfinite(wr) else float("nan")

        active_ret = r[active_is & np.isfinite(r)]
        inactive_ret = r[(~active_is) & np.isfinite(r)]

        fwd_mean = float(active_ret.mean()) if active_ret.size else float("nan")
        d = stats.cohens_d(active_ret, inactive_ret)
        t, p = stats.ttest_ind(active_ret, inactive_ret, alternative="greater")

        return EventStats(
            n_activations=n_act,
            win_rate=wr,
            base_rate=base_rate_is,
            lift=lift,
            fwd_return_mean=fwd_mean,
            cohens_d=d,
            t_stat=t,
            p_value=p,
        )

    # ------------------------------------------------------------------
    # Step 5 — regime sensitivity (in-sample)
    # ------------------------------------------------------------------

    def _measure_regimes(
        self,
        ic_cache: Dict[Tuple[str, int, str], Tuple[float, float, int]],
        active_is: np.ndarray,
        feature_is: pd.Series,
        fwd_is: pd.Series,
        target_is: Optional[pd.Series],
        regime_is: Optional[pd.Series],
        feature_name: str,
        h: int,
    ) -> RegimeAnalysis:
        """Per-regime IC and win rate, plus the dependency classification."""
        if regime_is is None:
            return RegimeAnalysis([], "unknown", [], [], float("nan"))

        cfg = self.config
        tgt = target_is.to_numpy() if target_is is not None else None
        tgt_valid = np.isfinite(tgt) if tgt is not None else None

        labels = list(regime_is.cat.categories) if hasattr(regime_is, "cat") else \
            list(pd.unique(regime_is.dropna()))

        per_regime: List[RegimeStat] = []
        evaluated = 0
        significant: List[str] = []
        weak: List[str] = []

        for label in labels:
            rmask = (regime_is == label).to_numpy()
            key = (feature_name, h, str(label))
            if key not in ic_cache:
                n_obs = int(
                    (rmask & feature_is.notna().to_numpy() & fwd_is.notna().to_numpy()).sum()
                )
                if n_obs < cfg.min_regime_obs:
                    ic_cache[key] = (float("nan"), float("nan"), n_obs)
                else:
                    ic_r, p_r = stats.spearmanr(
                        feature_is.to_numpy()[rmask], fwd_is.to_numpy()[rmask]
                    )
                    ic_cache[key] = (float(ic_r), float(p_r), n_obs)
            ic_r, p_r, n_obs = ic_cache[key]

            if n_obs < cfg.min_regime_obs:
                per_regime.append(
                    RegimeStat(str(label), n_obs, float("nan"), float("nan"),
                               float("nan"), "insufficient")
                )
                continue

            if tgt is not None:
                ev_in = active_is & rmask & tgt_valid
                wr_r = float(tgt[ev_in].mean()) if int(ev_in.sum()) else float("nan")
            else:
                wr_r = float("nan")

            strength = self._regime_strength(ic_r, p_r)
            per_regime.append(
                RegimeStat(str(label), n_obs, ic_r, p_r, wr_r, strength)
            )
            evaluated += 1
            if strength in ("strong", "moderate"):
                significant.append(str(label))
            else:
                weak.append(str(label))

        breadth = (len(significant) / evaluated) if evaluated else float("nan")
        dependency = self._dependency_type(evaluated, len(significant))

        return RegimeAnalysis(per_regime, dependency, significant, weak, breadth)

    @staticmethod
    def _regime_strength(ic: float, p: float) -> str:
        """Classify a regime's IC into strong / moderate / negligible."""
        if not np.isfinite(ic) or not np.isfinite(p):
            return "negligible"
        if p < 0.05 and abs(ic) >= 0.05:
            return "strong"
        if p < 0.05:
            return "moderate"
        return "negligible"

    @staticmethod
    def _dependency_type(evaluated: int, n_significant: int) -> str:
        """Map (evaluated, significant) regime counts to a dependency label."""
        if evaluated == 0:
            return "unknown"
        if n_significant == 0:
            return "broken"
        if n_significant == evaluated and evaluated >= 2:
            return "agnostic"
        if n_significant == 1:
            return "specific"
        return "conditional"

    # ------------------------------------------------------------------
    # Out-of-sample confirmation of the derived target
    # ------------------------------------------------------------------

    def _validate_oos(
        self,
        active: np.ndarray,
        fwd_h: np.ndarray,
        target_binary: Optional[pd.Series],
        derived: DerivedTarget,
        oos_start: int,
        n: int,
    ) -> Optional[OOSValidation]:
        """Replay the derived target on the held-out tail.

        The OOS window played no part in the derivation or in any in-sample
        measure; the derived ``(h*, sell_pct*, direction*)`` must confirm the
        oriented advantage here for the candidate to be promotable.  ``fwd_h``
        is the forward **log**-return at ``h*`` (matching the log-space
        derivation); the active-vs-inactive t-test nets out the common drift,
        so the confirmation reads the event's edge, not the trend.
        ``oos_start`` is the first OOS bar *after* the time budget's embargo
        (equal to the split when the embargo is 0).
        """
        n_oos = n - oos_start
        if n_oos <= 0:
            return None

        th = self.config.thresholds
        nan = float("nan")

        if derived.direction not in ("long", "short") or target_binary is None:
            return OOSValidation(n_oos, 0, nan, nan, nan, nan, nan, nan, False)

        orient = 1.0 if derived.direction == "long" else -1.0
        r = orient * fwd_h[oos_start:]
        act = active[oos_start:]

        tgt = target_binary.iloc[oos_start:].to_numpy()
        tgt_valid = np.isfinite(tgt)
        n_act = int((act & tgt_valid).sum())

        base = float(tgt[tgt_valid].mean()) if tgt_valid.any() else nan
        wr = float(tgt[act & tgt_valid].mean()) if n_act else nan
        lift = wr - base if np.isfinite(wr) and np.isfinite(base) else nan

        act_ret = r[act & np.isfinite(r)]
        inact_ret = r[(~act) & np.isfinite(r)]
        mean_adv = float(act_ret.mean()) if act_ret.size else nan
        t, p = stats.ttest_ind(act_ret, inact_ret, alternative="greater")

        # p-value alone determines passed — sample size is already encoded in p.
        passed = (
            np.isfinite(mean_adv) and mean_adv > 0
            and math.isfinite(p) and p < th.oos_max_p
        )

        mde = stats.min_detectable_effect(
            int(act_ret.size), int(inact_ret.size), th.oos_max_p
        )

        return OOSValidation(
            n_bars=n_oos,
            n_activations=n_act,
            mean_advantage=mean_adv,
            t_stat=t,
            p_value=p,
            win_rate=wr,
            base_rate=base,
            lift=lift,
            passed=bool(passed),
            min_detectable_effect=mde,
        )

    # ------------------------------------------------------------------
    # Step 6 — scoring
    # ------------------------------------------------------------------

    def _score(
        self,
        ic: ICResult,
        ev: EventStats,
        regime: RegimeAnalysis,
        derived: DerivedTarget,
        oos: Optional[OOSValidation],
    ) -> AlphaScore:
        """Composite alpha score and grade (doc Section 6.1/6.2).

        The composite is a weighted average of the signal-quality terms, then
        adjusted for statistical robustness:

        * ``cohens_d`` is normalised **signed** in ``[-1, 1]`` — a negative
          Cohen's d (the conditioned group does *worse* than the background)
          now *penalises* the score instead of being silently clipped to zero;
        * ``|z*|`` — the rotation-null standardised excess at ``h*`` (the
          edge-to-noise ratio) — enters as its own term;
        * a ``statistically_weak`` target (selected horizon outside the
          BH-significant set) has its composite multiplied by
          ``statistically_weak_penalty``, so a horizon picked by the very
          selection bias the FDR control guards against cannot rank highly;
        * a passing out-of-sample confirmation adds ``oos_bonus``.

        The result is clamped to ``[0, 1]``.
        """
        cfg = self.config
        w_ic, w_lift, w_d, w_z, w_breadth = cfg.score_weights

        ic_norm = _clamp01(abs(ic.ic) / 0.10) if np.isfinite(ic.ic) else 0.0
        lift_norm = _clamp01(ev.lift / 0.30) if np.isfinite(ev.lift) else 0.0
        # Signed: an adverse effect (cohens_d < 0) drags the score down.
        d_norm = (
            float(np.clip(ev.cohens_d / 0.80, -1.0, 1.0))
            if np.isfinite(ev.cohens_d) else 0.0
        )
        z_star = derived.t_stat_by_h.get(derived.holding_period_h, float("nan"))
        z_norm = _clamp01(abs(z_star) / 3.0) if np.isfinite(z_star) else 0.0
        breadth = regime.regime_breadth

        terms = [(w_ic, ic_norm), (w_lift, lift_norm), (w_d, d_norm), (w_z, z_norm)]
        if np.isfinite(breadth):
            terms.append((w_breadth, breadth))
        # else: no regime information — drop the breadth term and renormalise.

        total_w = sum(w for w, _ in terms)
        composite = sum(w * v for w, v in terms) / total_w if total_w else 0.0

        # Robustness adjustments: weak-horizon penalty, OOS-confirmation bonus.
        if derived.statistically_weak:
            composite *= cfg.statistically_weak_penalty
        if oos is not None and oos.passed:
            composite += cfg.oos_bonus
        composite = _clamp01(composite)

        return AlphaScore(
            ic_magnitude=float(abs(ic.ic)) if np.isfinite(ic.ic) else float("nan"),
            lift=ev.lift,
            cohens_d=ev.cohens_d,
            regime_breadth=breadth,
            composite_score=round(float(composite), 4),
            grade=_grade(composite),
        )

    # ------------------------------------------------------------------
    # Step 7 — contract compilation
    # ------------------------------------------------------------------

    def _build_contract(
        self,
        idx: int,
        cand: EventCandidate,
        derived: DerivedTarget,
        ic: ICResult,
        ev: EventStats,
        regime: RegimeAnalysis,
        oos: Optional[OOSValidation],
        score: AlphaScore,
        fdr_ok: bool,
    ) -> AlphaContract:
        """Assemble the AlphaContract and grade it (A–D).

        Only contracts with an undetermined direction are rejected.  All other
        measures (IC, lift, Cohen's d, FDR, OOS) produce non-blocking
        diagnostics that feed the grade but do not gate promotion.  Rule
        Discovery is the sole economic judge.
        """
        cfg = self.config
        th = cfg.thresholds

        # Hard gate: no actionable direction means nothing to hand off.  This
        # is the only cause that blocks promotion, so it is the only thing that
        # belongs in rejection_reasons.
        rejection_reasons: List[str] = []
        if derived.direction not in ("long", "short"):
            rejection_reasons.append(
                "no derivable target (no finite advantage on the grid)"
            )

        # Non-blocking diagnostics — inform the grade, do not gate promotion.
        # They live in their own field: a promoted contract routinely carries
        # several, and folding them into rejection_reasons made that field
        # consist almost entirely of non-rejections.
        diagnostics: List[str] = []
        if not ic.admitted:
            diagnostics.append(
                f"IC weak (|IC|={abs(ic.ic):.4f} < {th.ic_min_abs} "
                f"or p={ic.p_value:.4f})"
            )
        if np.isfinite(ev.lift) and ev.lift < th.min_lift:
            diagnostics.append(
                f"lift {ev.lift:.4f} < {th.min_lift}"
            )
        if np.isfinite(ev.cohens_d) and ev.cohens_d < th.min_cohens_d:
            diagnostics.append(
                f"cohens_d {ev.cohens_d:.4f} < {th.min_cohens_d}"
            )
        if ev.n_activations < _MIN_STATS_CASES:
            diagnostics.append(
                "IS sample too small for reliable statistics "
                f"(n_activations={ev.n_activations} < {_MIN_STATS_CASES})"
            )

        if th.use_fdr:
            if not fdr_ok:
                diagnostics.append(
                    f"not significant under BH FDR (q={th.fdr_q})"
                )
        else:
            if not (np.isfinite(ev.p_value) and ev.p_value < th.max_p_value):
                diagnostics.append(
                    f"p_value {ev.p_value:.6f} >= {th.max_p_value}"
                )

        if oos is not None:
            if oos.n_activations < _MIN_STATS_CASES:
                diagnostics.append(
                    "OOS sample too small for reliable statistics "
                    f"(n_oos_activations={oos.n_activations} < {_MIN_STATS_CASES})"
                )
            if (math.isfinite(oos.min_detectable_effect)
                    and np.isfinite(ev.cohens_d)
                    and oos.min_detectable_effect > abs(ev.cohens_d)):
                diagnostics.append(
                    f"OOS underpowered: MDE={oos.min_detectable_effect:.2f} "
                    f"> IS Cohen's d={ev.cohens_d:.2f}; OOS cannot confirm IS effect size"
                )
            if not oos.passed:
                diagnostics.append(
                    f"OOS weak (p={oos.p_value:.4f} vs {th.oos_max_p}, "
                    f"mean_adv={oos.mean_advantage:.5f}, n_act={oos.n_activations})"
                )

        # All directed contracts are promoted — Rule Discovery is the economic judge.
        promoted = derived.direction in ("long", "short")
        ms = self.market_structure

        return AlphaContract(
            alpha_id=self._alpha_id(idx),
            version="1.0",
            discovery_date=self._discovery_date(),
            status="HYPOTHESIS" if promoted else "REJECTED",
            asset=cfg.asset,
            exchange=cfg.exchange,
            timeframe=cfg.timeframe,
            direction=derived.direction,
            fee_per_side=cfg.fee_per_side,
            event_candidate_id=cand.event_id,
            event_expression=cand.expression,
            pattern_family=self._pattern_family(ms),
            derived_target=derived,
            base_rate=ev.base_rate,
            underlying_feature=ic,
            event_stats=ev,
            market_structure=ms,
            regime_analysis=regime,
            alpha_score=score,
            oos_validation=oos,
            promoted=promoted,
            rejection_reasons=rejection_reasons,
            diagnostics=diagnostics,
            fdr_promoted=bool(fdr_ok),
            dominant_window=cand.dominant_window(),
            nature=derived.nature,
            horizon_at_boundary=derived.horizon_at_boundary,
            promotion_route=derived.promotion_route,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _prepare_frame(self, kpi_table: pd.DataFrame) -> pd.DataFrame:
        """Return a chronologically-sorted copy with a DatetimeIndex.

        Accepts a DatetimeIndex or a ``timestamp_col`` holding datetimes,
        numeric Unix timestamps (unit auto-inferred), or ISO strings — the same
        contract as Event Discovery.  The timestamp column is dropped once the
        index is set so feature reconstruction sees only native data columns.
        """
        df = kpi_table.copy()
        ts_col = self.config.timestamp_col

        if isinstance(df.index, pd.DatetimeIndex):
            return df.sort_index()

        if ts_col not in df.columns:
            raise ValueError(
                f"Timestamp column '{ts_col}' not found and index is not a "
                "DatetimeIndex. Set AlphaConfig(timestamp_col='...')."
            )

        raw = df[ts_col]
        if pd.api.types.is_datetime64_any_dtype(raw):
            parsed = pd.to_datetime(raw)
        elif pd.api.types.is_numeric_dtype(raw):
            parsed = pd.to_datetime(raw, unit=_infer_timestamp_unit(raw))
        else:
            parsed = pd.to_datetime(raw)

        df = df.drop(columns=[ts_col])
        df.index = pd.DatetimeIndex(parsed.to_numpy(), name=ts_col)
        return df.sort_index()

    def _event_series(self, cand: EventCandidate) -> pd.Series:
        """Return the candidate's activation series on the **observed** candles.

        An Event Candidate *is* an activation function.  Alpha Discovery
        evaluates it on the candles it actually observes (the KPI frame) via the
        candidate's deterministic replay, :meth:`EventCandidate.apply`.  That
        replay consumes the event's frozen parameters verbatim — thresholds,
        window sizes, ``diffnorm_std``, class labels — and never re-derives any
        of them, so the "no-recompute" contract is honoured: the event is
        *re-evaluated*, not *re-fitted*.

        The pre-computed ``EventCandidate.event_series`` is a **cache** of that
        same function evaluated on the *training* candles.  It is reused as a
        transparent fast path only when its index is identical to the observed
        frame's, where the cached evaluation equals ``apply()`` exactly.  When
        the candle sets differ the cache is silently inapplicable — reindexing
        it would force every non-overlapping bar to "inactive", measuring the
        event against returns on bars where it was never evaluated — so the
        function is evaluated on the observed frame instead.

        Rolling transforms (``rolling_pctrank``, ``rolling_zscore``, ``delta``,
        crossings) depend on the bars preceding each one; when the observed
        candles differ from the training ones, activations near the start of the
        observed window reflect the history actually available there.  This is
        the honest value of a windowed feature given the observed data, not an
        inconsistency.

        When the observed frame differs from the training frame, this method
        also checks whether the re-evaluated activation count is dramatically
        lower than the stored count and emits a second diagnostic warning.  A
        near-zero count on the observed frame (< 10 % of training activations
        and fewer than 2 activations) means the event's rolling-transform
        thresholds are rarely met in the new data context — the most common
        cause is that the observed frame contains a long pre-training history
        whose higher volatility inflates the rolling-window baselines
        (pctrank, z-score) so that the thresholds calibrated on the training
        window are no longer crossed.

        Correct workflow for evaluating persisted events on additional bars
        ----------------------------------------------------------------
        Pass only the **original training data concatenated with the new bars**,
        not a broader historical dataset.  This preserves the same rolling
        baselines for the training-period bars and appends the new period at the
        end::

            # Build evaluation frame: training + new bars only
            eval_df = pd.concat([train_df, new_bars_df]).drop_duplicates('open_dt')
            ad = AlphaDiscovery(eval_df, candidates, AlphaConfig(train_ratio=1))
        """
        stored = cand.event_series
        if stored is not None and stored.index.equals(self._frame.index):
            return stored
        if stored is not None and not self._mismatch_warned:
            warnings.warn(
                "Alpha Discovery received candles whose index differs from the "
                "event's stored activation series; the event is evaluated as an "
                "activation function on the observed candles "
                "(EventCandidate.apply). Windowed transforms reflect the history "
                "available in the observed window.",
                stacklevel=2,
            )
            self._mismatch_warned = True
        replayed = cand.apply(self._frame)
        if stored is not None:
            stored_count = int(stored.fillna(0).astype(bool).sum())
            new_count = int(replayed.fillna(0).astype(bool).sum())
            if stored_count > 0 and new_count < 2 and new_count < stored_count * 0.10:
                warnings.warn(
                    f"Event '{cand.event_id}' fired {stored_count} times on the "
                    f"training frame but only {new_count} time(s) on the observed "
                    f"frame.  The rolling-transform baselines (pctrank, z-score) "
                    f"are likely shifted by pre-training history in the observed "
                    f"data, making the training-calibrated thresholds very hard to "
                    f"cross.  This will cause AlphaDiscovery to return "
                    f"direction='undetermined' (no derivable target).  "
                    f"To preserve the training context, pass "
                    f"pd.concat([train_df, new_bars_df]) instead of the full "
                    f"historical dataset.  "
                    f"Event expression: {cand.expression}",
                    stacklevel=2,
                )
        return replayed

    def _feature_series(self, comp) -> pd.Series:
        """Return the component's underlying continuous feature.

        Reads the column straight from the frame when it is already there —
        native features always are, and derived features (``ratio_…``,
        ``spread_…``) are too when the caller passes Event Discovery's
        post-pipeline table (``ed.df``).  Only when the column is absent is
        the feature replayed from the component's stored parameters
        (deterministic algebra on native columns — no re-fitting).
        """
        name = comp.source_feature
        # For categorical/binary transforms the raw column contains non-numeric
        # values; build_feature_series returns the 0/1 binarized version needed
        # for point-biserial IC measurement.
        if comp.transform in ("categorical_onehot", "binary_native"):
            return build_feature_series(comp, self._frame)
        if name in self._frame.columns:
            return self._frame[name]
        return build_feature_series(comp, self._frame)

    def _regime_series(self) -> Optional[pd.Series]:
        """Return the (optionally stability-filtered) regime series, or None."""
        cfg = self.config
        if cfg.regime_col not in self._frame.columns:
            return None
        regime = self._frame[cfg.regime_col]
        if cfg.use_stable_regime_only and cfg.regime_stable_col in self._frame.columns:
            stable = self._frame[cfg.regime_stable_col].astype(bool)
            regime = regime.where(stable)
        return regime

    def _rolling_ic_window(self) -> int:
        """Resolve the rolling-IC window in bars (default ≈ 60 days)."""
        cfg = self.config
        if cfg.rolling_ic_window is not None:
            return int(cfg.rolling_ic_window)
        bpd = cfg.bars_per_day or self._infer_bars_per_day()
        return max(2, int(round(60 * bpd)))

    def _infer_bars_per_day(self) -> float:
        """Infer bars-per-day from the median timestamp spacing (fallback 24).

        Only reached without a session: under :func:`forgedge.forge` the
        resolver has already written ``config.bars_per_day`` from the declared
        timeframe.  The measurement itself is the shared one, not a third
        private copy (F5, #179).
        """
        measured = measure_bar_hours(self._frame, self.config.timestamp_col)
        return 24.0 / measured if measured else 24.0

    def _alpha_id(self, idx: int) -> str:
        cfg = self.config
        stamp = self._discovery_date().replace("-", "")[2:]
        return f"ALPHA-{cfg.asset}-{cfg.timeframe}-{stamp}-{idx:03d}"

    def _discovery_date(self) -> str:
        return self.config.discovery_date or date.today().isoformat()

    @staticmethod
    def _pattern_family(ms: Optional[MarketStructure]) -> str:
        if ms is None or ms.expected_family == "none":
            return "unspecified"
        return ms.expected_family


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _clamp01(x: float) -> float:
    """Clamp a value to the closed unit interval [0, 1]."""
    if not np.isfinite(x):
        return 0.0
    return float(min(1.0, max(0.0, x)))


def _grade(score: float) -> str:
    """Map a composite score to a letter grade (doc Section 6.2).

    A  — strong evidence (≥ 0.75); B — solid (≥ 0.50);
    C  — moderate (≥ 0.25);        D — weak but still handed to Rule Discovery.
    """
    if score >= 0.75:
        return "A"
    if score >= 0.50:
        return "B"
    if score >= 0.25:
        return "C"
    return "D"
