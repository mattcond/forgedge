"""Main EventDiscovery orchestrator.

Usage
-----
    from forgedge import EventDiscovery

    df = pd.read_parquet("kpi_table.parquet")
    ed = EventDiscovery(df)
    candidates = ed.run()
"""
from __future__ import annotations

import logging
from dataclasses import replace

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ..timebudget import TimeBudget
from ..unset import UNSET
from ..resolver import resolve_config
from .and_composer import ANDComposer
from .classifier import TypeClassifier
from ..parallel import effective_workers, ordered_map, resolve_n_jobs
from .consistency_gate import (
    ConsistencyGate,
    _build_month_index,
    _chi2_ppf_095,
    _monthly_counts,
)
from .diversity_gate import apply_diversity_gate
from .event_generator import EventGenerator
from .feature_generator import FeatureGenerator
from .models import (
    ActivationStats,
    ColumnType,
    EventCandidate,
    EventComponent,
    FoldResult,
    GateParams,
    GateResult,
    RawEvent,
    ValidationResult,
    _PackedActivation,
    pack_raw_event,
    EventWalkForwardConfig,
)
from .transform_layer import TransformLayer

logger = logging.getLogger(__name__)

#: Below this fraction of raw candidates surviving the Consistency Gate,
#: ``event_distribution_report`` appends a parameter suggestion (#215).
_LOW_SURVIVAL_THRESHOLD = 0.15


class _RawEventGateStats:
    """Incrementally collected ``GateResult`` scalars for every raw candidate
    gated in ``EventDiscovery.run()`` (#232).

    Exists so ``event_distribution_report`` never needs the raw candidates
    themselves (each carrying a full-length activation series) — only these
    four scalars per candidate, which is what let generation and gating be
    interleaved (freeing a gate-failing candidate's series immediately)
    without losing any of the report's data.
    """

    __slots__ = ("mean_tpm", "index_of_dispersion", "n_episodes", "episode_index_of_dispersion")

    def __init__(self) -> None:
        self.mean_tpm: list[float] = []
        self.index_of_dispersion: list[float] = []
        self.n_episodes: list[int] = []
        self.episode_index_of_dispersion: list[float] = []

    def add(self, result: "GateResult") -> None:
        self.mean_tpm.append(result.mean_tpm)
        self.index_of_dispersion.append(result.index_of_dispersion)
        self.n_episodes.append(result.n_episodes)
        self.episode_index_of_dispersion.append(result.episode_index_of_dispersion)

    @property
    def n_raw(self) -> int:
        return len(self.mean_tpm)

    def mean_tpm_arr(self) -> np.ndarray:
        return np.array(self.mean_tpm)

    def index_of_dispersion_arr(self) -> np.ndarray:
        return np.array(self.index_of_dispersion)

    def n_episodes_arr(self) -> np.ndarray:
        return np.array(self.n_episodes, dtype=np.float64)

    def episode_index_of_dispersion_arr(self) -> np.ndarray:
        return np.array(self.episode_index_of_dispersion)


@dataclass
class DiscoveryConfig:
    """Configuration for the EventDiscovery pipeline.

    Attributes
    ----------
    gate_params : GateParams
        Thresholds for the Consistency Gate (Step 4).  Defaults to
        ``GateParams()`` — episode counting, min_tpm=0.5, dispersion_margin=1.3
        (``max_dispersion=1.5`` is present but unread in episode mode, #205).
    max_categorical_classes : int
        Categorical columns with more distinct values than this limit are
        classified but excluded from the event generation pipeline.
    scale_free_overrides : dict[str, bool] or None
        Manual scale-free flags for specific columns, passed directly to
        ``TypeClassifier``.  Useful when the automatic heuristic
        produces a wrong result (e.g. short history for RSI).
    timestamp_col : str
        Name of the datetime column in the KPI table.  Also accepted as the
        index name when the DataFrame uses a DatetimeIndex.
    max_and_components : int
        Maximum number of single events to combine in one AND composition
        *inside Module 1* (structural, returns-blind pairing — tpm/dispersion/
        ``transform_key`` only). ``1`` disables AND composition entirely (only
        single events are returned) — the default, and the precondition
        ``forge(two_pass_composition=True)`` requires, since composition
        happens after M2's first pass instead (issue #254). ``2`` generates
        single + pair events structurally; ``3`` adds triples. Raise this only
        when running the legacy single-pass path (``two_pass_composition=False``)
        or a caller — like :class:`~forgedge.target_optimizer.TargetOptimizer`,
        which composes atoms before any return is seen and sets its own value
        explicitly — that never goes through the two-pass stage at all.
    train_ratio : float
        Fraction of bars (0 < train_ratio ≤ 1.0) used for the in-sample
        discovery pipeline.  The remaining ``1 - train_ratio`` fraction
        is reserved as OOS data for walk-forward validation.  Default
        ``1.0`` uses all available data (no split).

        The split is **temporal** — the first ``train_ratio`` rows are IS
        and the remainder are OOS.  All pipeline steps (classification,
        feature generation, threshold calibration, gate) operate on IS
        data only; the OOS period is never seen during discovery.
    walk_forward : EventWalkForwardConfig or None
        Walk-forward validation settings.  When set (and ``train_ratio <
        1.0``), every discovered candidate is replayed on ``n_splits``
        equal OOS windows and evaluated against a scaled Consistency Gate.
        Candidates that pass in at least ``min_pass_rate`` windows are
        marked ``validation.passed = True``.  When ``None`` (default) or
        when ``train_ratio == 1.0``, no OOS validation is performed.
    diversity_gate_enabled : bool
        When ``True``, applies a Jaccard-based deduplication step after
        ``ConsistencyGate`` and before ``ANDComposer``.  Near-duplicate
        events (Jaccard ≥ ``diversity_threshold``) are removed, keeping
        the event with the highest activation count.  Defaults to ``False``
        (opt-in, no breaking change).
    diversity_threshold : float
        Maximum tolerated Jaccard similarity between any two kept events.
        Only used when ``diversity_gate_enabled=True``.  Default ``0.85``
        removes only the ~5% most structurally redundant events (exact
        duplicates and quantisation collisions) while preserving 93% of
        viable AND pairs.  Empirical distribution on 12 months H1 data:
        p75=0.095, p95=0.285, p99=0.469 — values above 0.70 represent
        genuine near-duplicates.
    indicator_lag_cross_lags : tuple[int, ...]
        Lag set for the indicator × OHLC-base cross-time feature family
        (issue #165, e.g. ``close_sma_12[t] > low[t-3]``), restricted to
        price-scale indicators (SMA/EMA/WMA/HMA) vs a raw OHLC base, ratio
        only, identity transform only — see
        ``FeatureGenerator._generate_indicator_lag_cross``. Default ``(1,
        3)``, deliberately smaller than the global ``DELTA_LAGS = (1, 3, 6,
        12)`` used elsewhere, to keep this always-on family's growth small.
        The same default is documented in ``kpi_builder``'s
        ``default_enricher.yaml`` for cross-reference; it is not read from
        there at runtime (this field is the actual source of truth — reading
        it from kpi_builder's config would need a new runtime dependency on
        PyYAML and a coupling to a specific config file path that doesn't
        otherwise exist between the two modules). Pass ``()`` to disable
        this family entirely.
    retain_raw_events : bool
        Whether ``self.raw_events`` (the full pre-gate candidate population,
        every one carrying its own full-length activation series) stays
        resident after ``.run()`` completes. Default ``False`` (issue #254
        Phase 8) — the common case is the standard ``forge()`` pipeline, which
        never reads ``.raw_events``: a gate-failing candidate's series is
        freed as soon as it's evaluated instead of staying alive for the rest
        of the run (#232) — measured 4.2x less memory retained by the
        candidate population on a 50874-candidate pool where ~24% passed the
        gate, and ~2x less peak RSS end-to-end at realistic scale.
        ``event_distribution_report`` is unaffected either way — it only ever
        needed each candidate's already-computed ``GateResult`` scalars, never
        the series itself. :class:`~forgedge.target_optimizer.TargetOptimizer`
        reads ``ed.raw_events`` directly (before the Consistency Gate) and
        sets ``True`` explicitly on its own default config rather than relying
        on this one. Set it per use, not globally, for any other caller that
        reads ``.raw_events``.
    kpi_width_warn : int
        Above this many numeric KPI columns, :func:`~forgedge.config_report`
        (and ``forge()``'s own report) raises the ``kpi_width_high`` warning
        with an estimate of M1's raw events and candidate column pairs
        (#310: multi-timeframe columns multiply the table).  Advisory only —
        nothing is capped.  Default ``200``: the default KPI Builder table
        (~120 numeric columns) plus five higher timeframes with the reduced
        indicator set stays below it.
    cross_timeframe_pairing : bool
        Pair base-timeframe KPI columns with the re-aggregated higher-timeframe
        ones (#311): same indicator at any period (``diffnorm``, plus ``ratio``
        on positive levels), base ``close`` vs re-aggregated moving averages
        (``spread_pct``) and within re-aggregated Bollinger bands
        (``bb_pct_b``).  Never two re-aggregated timeframes against each
        other.  Default ``True``; a no-op on a table without ``*_SUC<TF>`` /
        ``*_SUR<TF>`` columns.  ``False`` keeps only the same-timeframe
        derivations of #310.
    """

    gate_params: GateParams = field(default_factory=GateParams)
    max_categorical_classes: int = 20
    scale_free_overrides: Optional[dict[str, bool]] = None
    timestamp_col: str = UNSET
    max_and_components: int = 1
    train_ratio: float = 1.0
    walk_forward: Optional[EventWalkForwardConfig] = None
    diversity_gate_enabled: bool = False
    diversity_threshold: float = 0.85
    indicator_lag_cross_lags: tuple[int, ...] = (1, 3)
    retain_raw_events: bool = False
    kpi_width_warn: int = 200
    cross_timeframe_pairing: bool = True


class EventDiscovery:
    """FORGE Event Discovery module — Steps 0 through 5.

    Parameters
    ----------
    kpi_table:
        DataFrame with OHLCV columns and technical indicators.
        Must contain a datetime column (default ``open_dt``) or a
        DatetimeIndex.
    config:
        Optional configuration object.  Defaults to sensible values.
    time_budget:
        Optional session :class:`~forgedge.timebudget.TimeBudget`.  When
        given, its ``split`` overrides ``config.train_ratio`` as the IS
        boundary, so threshold discovery reads the same in-sample window as
        the downstream modules (one temporal axis for the whole session).
        Event Discovery never sees returns, so no purge/embargo applies here
        — only the boundary alignment.  ``None`` (default) keeps the
        config-driven split.
    n_jobs : int
        Worker processes for the per-feature transform / generate / gate loop
        (``-1`` = every core).  Default ``1`` (sequential).  Results are
        identical for any value; ``retain_raw_events=True`` and small tables
        stay sequential.
    """

    def __init__(
        self,
        kpi_table: pd.DataFrame,
        config: Optional[DiscoveryConfig] = None,
        time_budget: Optional["TimeBudget"] = None,
        n_jobs: int = 1,
    ):
        self.n_jobs = resolve_n_jobs(n_jobs)
        self.df = kpi_table.copy()
        self.config = resolve_config(config or DiscoveryConfig(), "event_discovery")
        self.time_budget = time_budget
        self._classifications: Optional[dict] = None
        self._candidates: Optional[list[EventCandidate]] = None
        self._timestamps: Optional[pd.Series] = None
        self._split_idx: int = 0
        self._raw_events: Optional[list[RawEvent]] = None
        self.event_distribution_report: Optional[str] = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self) -> list[EventCandidate]:
        """Execute the full five-step pipeline and return Event Candidates.

        Pipeline steps
        --------------
        0. **TypeClassifier**: classifies every non-skipped column as
           CONTINUOUS, BINARY, or CATEGORICAL and detects scale-free
           behaviour for continuous columns.

        1. **FeatureGenerator**: builds the extended feature catalog —
           scale-free arity-1 pass-throughs, arity-2 ratio/spread_pct
           features, and arity-3 Bollinger/%B/rolling-range position features.

        2. **TransformLayer**: applies identity (scale-free only), rolling
           pctrank, rolling zscore, and delta transforms to every feature
           in the catalog, producing a flat list of TransformedSeries.

        3. **EventGenerator**: converts each TransformedSeries into threshold
           and crossing boolean events.  Binary and categorical columns are
           handled separately (no transform needed).

        4. **ConsistencyGate**: filters raw events by their temporal
           activation pattern (volume, coverage, concentration, frequency).

        5. **ANDComposer**: pairs (and optionally triples) the passing events
           with logical AND and re-applies the gate on the composed result.

        All passing single events and passing composed events are promoted
        to ``EventCandidate`` objects and stored in ``self._candidates``.

        Returns
        -------
        list[EventCandidate]
            All events (single and AND-composed) that passed the
            Consistency Gate.
        """
        cfg = self.config

        # Parse timestamps on the full df (sets DatetimeIndex, drops ts_col)
        timestamps = self._prepare_timestamps()
        self._timestamps = timestamps
        n = len(self.df)

        # Determine IS boundary — temporal split, never random.  An explicit
        # session TimeBudget wins over the config ratio (single time axis).
        if self.time_budget is not None:
            # `event_split_idx`, not `split`: the session axis records M1's own
            # cut, which under the presets is the whole span by choice — M1
            # never observes the forward return (invariant #1), so it is the
            # one module the OOS reserve does not exist to protect (F6, #180).
            # It falls back to `split` when unset, so a caller-supplied budget
            # still drives M1 exactly as before.
            split_idx = min(max(int(self.time_budget.event_split_idx), 1), n)
        else:
            split_idx = max(1, int(n * cfg.train_ratio)) if cfg.train_ratio < 1.0 else n
        self._split_idx = split_idx

        # Save the full native df (DatetimeIndex set, original feature columns)
        # before FeatureGenerator adds derived columns.  Used to supply rolling
        # context to apply() calls during walk-forward validation.
        full_df_native = self.df.copy() if split_idx < n else None
        full_timestamps = timestamps.copy() if split_idx < n else None

        # Restrict pipeline to IS
        if split_idx < n:
            self.df = self.df.iloc[:split_idx].copy()
            timestamps = timestamps.iloc[:split_idx].reset_index(drop=True)

        # Step 0 — classify columns (IS only)
        classifier = TypeClassifier(
            max_categorical_classes=cfg.max_categorical_classes,
            scale_free_overrides=cfg.scale_free_overrides or {},
        )
        classifications = classifier.fit(self.df)
        self._classifications = classifications

        continuous_cls = {
            col: cls for col, cls in classifications.items()
            if cls.col_type == ColumnType.CONTINUOUS
        }
        binary_cls = {
            col: cls for col, cls in classifications.items()
            if cls.col_type == ColumnType.BINARY
        }
        categorical_cls = {
            col: cls for col, cls in classifications.items()
            if cls.col_type == ColumnType.CATEGORICAL
            and cls.n_distinct <= cfg.max_categorical_classes
        }

        # Step 1 — generate derived features for continuous columns (IS)
        fg = FeatureGenerator()
        extended_df, derived_meta = fg.generate(
            self.df, classifications,
            indicator_lag_cross_lags=cfg.indicator_lag_cross_lags,
            cross_timeframe_pairing=cfg.cross_timeframe_pairing,
        )
        extended_df.index = self.df.index
        self.df = extended_df

        # Step 2 — temporal transforms (IS) are applied per feature column
        # inside the generation loop below, so one column's transformed
        # series exist only while its events are generated and gated.

        # Steps 3-4 — generate boolean events and gate them per batch (IS).
        # Interleaved rather than "generate everything, then filter" (#232):
        # a candidate's own activation series is the memory-heavy part of a
        # RawEvent (one full-length series per candidate), and on a rich KPI
        # Table the raw candidate count can reach tens of thousands before
        # the gate ever runs, most of which fail it. Gating each batch (one
        # TransformedSeries' worth of threshold events, or one binary/
        # categorical column's) as it's generated lets a failing candidate's
        # series be freed immediately — measured 4.2x less memory retained
        # by the candidate population on a 50874-candidate pool where ~24%
        # passed the gate. `cfg.retain_raw_events` (default `True`, needed by
        # `TargetOptimizer`) controls whether the full pre-gate population is
        # still accumulated into `self._raw_events` afterward; the
        # distribution-report statistics below are collected either way,
        # since they only ever needed each candidate's `GateResult` scalars.
        ev_gen = EventGenerator()
        gate = ConsistencyGate(cfg.gate_params)
        month_index, n_total_months = _build_month_index(timestamps)

        raw_events: Optional[list[RawEvent]] = [] if cfg.retain_raw_events else None
        passing_single: list[RawEvent] = []
        gate_stats = _RawEventGateStats()

        def _gate_batch(events: list[RawEvent]) -> None:
            for ev in events:
                result = gate.evaluate_series(ev.series, month_index, n_total_months)
                ev.gate_result = result
                gate_stats.add(result)
                if raw_events is not None or result.passed:
                    pack_raw_event(ev)  # retained: store the activation packed
                if raw_events is not None:
                    raw_events.append(ev)
                if result.passed:
                    passing_single.append(ev)

        # Continuous features: transform → generate → gate, one feature
        # column at a time.  Columns are independent, so with `n_jobs > 1`
        # they are spread over worker processes; each worker returns only its
        # *passing* events (activation compressed to int8) plus every event's
        # GateResult scalars, in column order — identical to the sequential
        # run.  Retaining the full raw population needs every event back in
        # this process, so `retain_raw_events` stays sequential.
        cols = [c for c in derived_meta if c in extended_df.columns]
        workers = (
            1 if raw_events is not None
            else effective_workers(self.n_jobs, len(cols), _MIN_COLUMNS_PER_WORKER)
        )
        if workers <= 1:
            transformer = TransformLayer()
            for col in cols:
                for ts in _transform_column(transformer, extended_df, col, derived_meta[col]):
                    _gate_batch(ev_gen.generate_from_transformed(ts, ts_col=cfg.timestamp_col))
        else:
            index = extended_df.index
            for passing, results in ordered_map(
                _ed_worker_column, cols, workers,
                initializer=_ed_worker_init,
                initargs=(extended_df, derived_meta, cfg.gate_params,
                          month_index, n_total_months, cfg.timestamp_col),
                chunksize=max(1, len(cols) // (workers * 8)),
            ):
                for r in results:
                    gate_stats.add(r)
                for ev in passing:
                    _restore_activation(ev, index)
                    passing_single.append(ev)

        for col in binary_cls:
            if col in self.df.columns:
                _gate_batch(ev_gen.generate_from_binary(self.df[col], col))

        for col in categorical_cls:
            if col in self.df.columns:
                _gate_batch(
                    ev_gen.generate_from_categorical(
                        self.df[col], col, cfg.max_categorical_classes
                    )
                )

        self._raw_events = raw_events

        # Step 4b — Diversity Gate (opt-in): Jaccard deduplication before AND pool
        if cfg.diversity_gate_enabled:
            passing_single = apply_diversity_gate(
                passing_single, threshold=cfg.diversity_threshold
            )

        # Step 5 — AND composition + gate on composed events (IS)
        composer = ANDComposer(gate)
        passing_composed = composer.compose(
            passing_single, timestamps, max_components=cfg.max_and_components
        )

        all_passing = passing_single + passing_composed

        self.event_distribution_report = self._build_event_distribution_report(
            gate_stats, len(passing_single), timestamps, cfg
        )
        logger.info(self.event_distribution_report)

        # Build EventCandidate objects
        candidates = [
            self._to_candidate(ev, idx, timestamps)
            for idx, ev in enumerate(all_passing)
        ]

        # Walk-forward OOS validation
        if full_df_native is not None and cfg.walk_forward is not None:
            oos_df = full_df_native.iloc[split_idx:]
            oos_ts = full_timestamps.iloc[split_idx:].reset_index(drop=True)
            # Provide IS tail as rolling context (max window = 168 bars)
            is_context = full_df_native.iloc[max(0, split_idx - _MAX_CONTEXT_BARS) : split_idx]
            for cand in candidates:
                cand.validation = self._run_walk_forward(
                    cand, oos_df, oos_ts, is_context, cfg
                )

        self._candidates = candidates
        return candidates

    def _build_event_distribution_report(
        self,
        gate_stats: "_RawEventGateStats",
        n_passed: int,
        timestamps: pd.Series,
        cfg: "DiscoveryConfig",
    ) -> str:
        """Build the always-computed M1 candidate-distribution diagnostic (#215).

        ``config_report()`` is blind to data by construction (it must resolve
        without a frame), so it can only catch config-vs-config incoherence —
        never config-vs-real-candidate-statistics incoherence.  A preset can
        be internally coherent and still reject every candidate a specific
        asset actually produces, and nothing said so until now: the M1 stage
        log line only reported a bare count.  This aggregates the
        ``GateResult`` scalars already collected into ``gate_stats`` for every
        raw (pre-AND-composition) event as it was gated (#232 — collected
        whether or not ``cfg.retain_raw_events`` keeps the events themselves
        around, since only these scalars, never the full candidate, were ever
        needed here) — no new data pass, no opt-out needed (negligible cost
        even on ``_MAX_PAIRS``-bounded batch runs).

        Below a 15% gate-survival rate it also appends a concrete parameter
        suggestion at the observed median on both measures, styled like the
        resolver's own ``Constraint`` checks (state the measured fact with
        numbers, then the fix with numbers).
        """
        params = cfg.gate_params
        n_raw = gate_stats.n_raw
        if n_raw == 0:
            return "M1 Event Discovery — 0 candidati generati (nessuna feature/evento producibile)."

        _, n_total_months = _build_month_index(timestamps)
        episode_mode = params.event_counting == "episode"

        if episode_mode:
            poisson_floor = (
                _chi2_ppf_095(n_total_months - 1) / (n_total_months - 1)
                if n_total_months > 1 else 0.0
            )
            eff_dispersion_threshold = poisson_floor * params.dispersion_margin
            rates = (
                gate_stats.n_episodes_arr() / n_total_months if n_total_months > 0
                else np.zeros(n_raw)
            )
            dispersions = gate_stats.episode_index_of_dispersion_arr()
        else:
            poisson_floor = 0.0
            eff_dispersion_threshold = params.max_dispersion
            rates = gate_stats.mean_tpm_arr()
            dispersions = gate_stats.index_of_dispersion_arr()

        valid_dispersions = dispersions[~np.isnan(dispersions)]
        rate_p50 = float(np.median(rates))
        rate_below_pct = float((rates < params.min_tpm).mean() * 100.0)
        has_dispersion = len(valid_dispersions) > 0
        disp_p50 = float(np.median(valid_dispersions)) if has_dispersion else float("nan")
        disp_above_pct = (
            float((valid_dispersions > eff_dispersion_threshold).mean() * 100.0)
            if has_dispersion else 0.0
        )

        survival_pct = n_passed / n_raw * 100.0
        lines = [
            f"M1 Event Discovery — {n_raw} candidati generati, {n_passed} superano il "
            f"Consistency Gate ({survival_pct:.1f}%).",
            f"tpm osservato: mediana={rate_p50:.2f} "
            f"(soglia min_tpm={params.min_tpm}, {rate_below_pct:.1f}% sotto soglia).",
        ]
        if has_dispersion:
            lines.append(
                f"dispersione osservata: mediana={disp_p50:.2f} "
                f"(soglia effettiva={eff_dispersion_threshold:.2f}, "
                f"{disp_above_pct:.1f}% sopra soglia)."
            )

        if survival_pct < _LOW_SURVIVAL_THRESHOLD * 100.0:
            suggestion = f"min_tpm<={rate_p50:.2f}"
            if has_dispersion:
                if episode_mode and poisson_floor > 0:
                    suggestion += f", dispersion_margin>={disp_p50 / poisson_floor:.2f}"
                elif not episode_mode:
                    suggestion += f", max_dispersion>={disp_p50:.2f}"
            lines.append(
                f"Meno del 15% dei candidati generati supera il Consistency Gate "
                f"({n_passed}/{n_raw} = {survival_pct:.1f}%).\n"
                f"Prova questi parametri (mediana osservata su tpm e dispersione): "
                f"{suggestion}."
            )

        return "\n".join(lines)

    def get_classifications(self) -> Optional[dict]:
        """Return the column classifications from Step 0.

        Available only after ``run()`` has been called.  Returns the
        raw ``dict[str, ColumnClassification]`` produced by TypeClassifier,
        which is useful for debugging scale-free detection results and
        verifying that expected columns were not skipped.

        Returns
        -------
        dict[str, ColumnClassification] or None
            None if ``run()`` has not been called yet.
        """
        return self._classifications

    def summary(self) -> pd.DataFrame:
        """Return a summary DataFrame of all Event Candidates.

        Flattens each candidate's ``to_dict()`` output (excluding the
        nested ``components`` list) into a single row.  When no candidates
        were found, returns an empty DataFrame with the correct column schema
        so that downstream code can rely on the column names without
        special-casing the empty case.

        Raises
        ------
        RuntimeError
            If called before ``run()``.

        Returns
        -------
        pd.DataFrame
            Columns: event_id, status, expression, n_activations,
            n_active_months, zero_months, max_monthly_share, mean_tpm,
            gate_passed.
        """
        if self._candidates is None:
            raise RuntimeError("Call run() before summary().")
        _base_cols = [
            "event_id", "status", "expression",
            "n_activations", "n_active_months", "zero_months",
            "max_monthly_share", "mean_tpm", "index_of_dispersion", "gate_passed",
        ]
        _oos_cols = ["oos_pass_rate", "oos_n_passed", "oos_n_folds", "oos_stable"]
        rows = [c.to_dict() for c in self._candidates]
        has_validation = any(c.validation is not None for c in self._candidates)
        _summary_cols = _base_cols + (_oos_cols if has_validation else [])
        if not rows:
            return pd.DataFrame(columns=_summary_cols)
        flat = [{k: v for k, v in row.items() if k != "components"} for row in rows]
        return pd.DataFrame(flat)

    def validated_candidates(self) -> list[EventCandidate]:
        """Return only the candidates that passed walk-forward OOS validation.

        Requires ``DiscoveryConfig(train_ratio=..., walk_forward=EventWalkForwardConfig(...))``.
        Call ``run()`` first.

        Returns
        -------
        list[EventCandidate]
            Subset of ``self._candidates`` with ``validation.passed == True``.

        Raises
        ------
        RuntimeError
            If ``run()`` has not been called, or if walk-forward validation was
            not configured.
        """
        if self._candidates is None:
            raise RuntimeError("Call run() first.")
        if self.config.walk_forward is None or self.config.train_ratio >= 1.0:
            raise RuntimeError(
                "Walk-forward validation was not configured. "
                "Set DiscoveryConfig(train_ratio=<float<1>, walk_forward=EventWalkForwardConfig(...))"
                " and call run() again."
            )
        return [c for c in self._candidates if c.validation is not None and c.validation.passed]

    @property
    def raw_events(self) -> Optional[list[RawEvent]]:
        """Pre-gate raw events from Step 3. Available only after run(),
        and only when ``config.retain_raw_events`` is ``True`` (the default)
        — ``None`` otherwise (#232)."""
        return self._raw_events

    @property
    def is_period(self) -> Optional[tuple]:
        """(start, end) timestamps of the in-sample period, or None before run()."""
        if self._timestamps is None or self._split_idx == 0:
            return None
        ts = self._timestamps
        end_idx = min(self._split_idx, len(ts)) - 1
        return (ts.iloc[0], ts.iloc[end_idx])

    @property
    def oos_period(self) -> Optional[tuple]:
        """(start, end) timestamps of the OOS period, or None when no split was made."""
        if self._timestamps is None:
            return None
        ts = self._timestamps
        if self._split_idx >= len(ts):
            return None
        return (ts.iloc[self._split_idx], ts.iloc[-1])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prepare_timestamps(self) -> pd.Series:
        """Parse and normalise the timestamp column, setting a DatetimeIndex.

        Accepts the following input formats (checked in order):

        1. **DatetimeIndex** — used as-is; the index name is preserved.
        2. **Datetime-typed column** (``datetime64``, ``pd.Timestamp``) — parsed
           with ``pd.to_datetime`` and no unit conversion needed.
        3. **Numeric column** — the unit (``s`` / ``ms`` / ``us`` / ``ns``) is
           inferred automatically from the median value:

           ============  =================  ========================
           Unit          Median range       Approximate epoch range
           ============  =================  ========================
           seconds       1e9 – 1e10         2001 – 2286
           milliseconds  1e12 – 1e13        2001 – 2286
           microseconds  1e15 – 1e16        2001 – 2286
           nanoseconds   > 1e16             2001 – 2286
           ============  =================  ========================

        4. **String column** — passed directly to ``pd.to_datetime`` for
           ISO-8601 parsing.

        After parsing, ``self.df`` is updated so that:

        * The DatetimeIndex is set to the parsed timestamps.
        * The original timestamp column is **dropped** from ``self.df``
          (it is redundant once the index is set and would confuse the
          TypeClassifier).

        The returned Series has a plain ``RangeIndex`` so that pipeline
        steps that use positional alignment continue to work correctly.
        The DatetimeIndex is re-attached to ``event_series`` in
        ``_to_candidate`` so that callers can call ``resample`` directly.

        Raises
        ------
        ValueError
            If no timestamp source is found.

        Returns
        -------
        pd.Series
            Datetime series with RangeIndex, length ``n_rows``.
        """
        ts_col = self.config.timestamp_col

        # ── Case 1: already a DatetimeIndex ──────────────────────────────
        if isinstance(self.df.index, pd.DatetimeIndex):
            ts = self.df.index.to_series().reset_index(drop=True)
            # keep DatetimeIndex on self.df (drop=True avoids duplicate col)
            self.df = self.df.reset_index(drop=True)
            self.df.index = pd.DatetimeIndex(ts.values, name=ts_col)
            self.df = self.df.sort_index()
            return self.df.index.to_series().reset_index(drop=True)

        # ── Case 2 / 3 / 4: column-based ─────────────────────────────────
        if ts_col not in self.df.columns:
            raise ValueError(
                f"Timestamp column '{ts_col}' not found and index is not a "
                "DatetimeIndex.  Pass the correct column name via "
                "DiscoveryConfig(timestamp_col='...')."
            )

        raw = self.df[ts_col]

        if pd.api.types.is_datetime64_any_dtype(raw):
            # already datetime
            parsed = raw.reset_index(drop=True)
        elif pd.api.types.is_numeric_dtype(raw):
            unit = _infer_timestamp_unit(raw)
            parsed = pd.to_datetime(raw, unit=unit).reset_index(drop=True)
        else:
            # string / object — let pandas infer the format
            parsed = pd.to_datetime(raw).reset_index(drop=True)

        self.df = self.df.drop(columns=[ts_col]).reset_index(drop=True)
        self.df.index = pd.DatetimeIndex(parsed.values, name=ts_col)
        self.df = self.df.sort_index()
        return self.df.index.to_series().reset_index(drop=True)

    def _to_candidate(
        self,
        ev: RawEvent,
        idx: int,
        timestamps: pd.Series,
    ) -> EventCandidate:
        """Promote a passing RawEvent to an EventCandidate.

        Thin wrapper around the module-level :func:`raw_event_to_candidate`,
        supplying this instance's ``timestamp_col``/``gate_params``. Kept as
        a method so the rest of ``run()`` doesn't change; the free function
        exists so a composition stage outside ``EventDiscovery`` (e.g. a
        grade-guided composer running after Alpha Discovery, issue #254) can
        promote its own composed ``RawEvent``s to fresh ``EventCandidate``s
        without needing an ``EventDiscovery`` instance.
        """
        return raw_event_to_candidate(
            ev, idx, timestamps,
            timestamp_col=self.config.timestamp_col,
            gate_params=self.config.gate_params,
        )

    def _run_walk_forward(
        self,
        cand: EventCandidate,
        oos_df: pd.DataFrame,
        oos_ts: pd.Series,
        is_context: pd.DataFrame,
        cfg: "DiscoveryConfig",
    ) -> Optional[ValidationResult]:
        """Evaluate a candidate on N equal OOS windows and return aggregated result.

        Each fold is evaluated independently:

        1. A context window (last ``_MAX_CONTEXT_BARS`` IS bars) is prepended
           to the fold so that rolling transforms at the fold start have IS
           lookback — avoiding artificial NaN warmup.
        2. ``EventCandidate.apply()`` reconstructs the event series from native
           columns using stored parameters (no IS data leakage).
        3. The Consistency Gate is evaluated with proportionally scaled params
           (unless ``wf.oos_gate_params`` is set explicitly).

        Parameters
        ----------
        cand : EventCandidate
        oos_df : pd.DataFrame
            OOS portion of the native df (DatetimeIndex, no ts_col).
        oos_ts : pd.Series
            Datetime series aligned to ``oos_df`` with RangeIndex.
        is_context : pd.DataFrame
            Last ≤ ``_MAX_CONTEXT_BARS`` IS bars used as rolling warmup.
        cfg : DiscoveryConfig

        Returns
        -------
        ValidationResult or None
            None when OOS data is too short to form even one fold.
        """
        wf = cfg.walk_forward
        n_oos = len(oos_df)
        # Not session-resolved, and deliberately: solving `n_splits` needs the
        # OOS span (`n_splits = floor(OOS_months x rate / MIN_FOLD_LAMBDA)`),
        # and the resolver's derive half is blind to the data so that
        # `config_report()` resolves to exactly what a run will use.  The
        # config-level check reports the value to set instead; adapting it
        # automatically belongs here, where the frame is, not there.
        n_splits = max(int(wf.n_splits), 1)
        fold_size = n_oos // n_splits
        if fold_size < 2:
            return None

        # The candidate's own in-sample rate is the null this is measured
        # against — it varies per candidate, unlike the *configured* rate the
        # config-level check uses.  "Does this candidate keep doing what it was
        # discovered doing" is the question; its own rate is the reference.
        is_rate = float(getattr(cand.activation_stats, "mean_tpm", 0.0) or 0.0)

        # `min_episodes` is an absolute count and does not survive being
        # applied to a shorter window: on a 2.0-month fold the class default of
        # 10 demands 5.0 episodes/month against an in-sample requirement of 1.0
        # (F1).  It is a statistical-power guard for the discovery window; out
        # of sample the power question is answered by `indeterminate` below.
        base_params = wf.oos_gate_params or cfg.gate_params
        oos_params = replace(base_params, min_episodes=0)

        fold_results: list[FoldResult] = []

        for i in range(n_splits):
            start = i * fold_size
            end = start + fold_size if i < n_splits - 1 else n_oos

            # Prepend IS context for rolling warmup, then take fold rows only
            fold_with_ctx = pd.concat([is_context, oos_df.iloc[start:end]])
            full_series = cand.apply(fold_with_ctx)
            fold_series = full_series.iloc[len(is_context):].reset_index(drop=True)
            fold_ts = oos_ts.iloc[start:end].reset_index(drop=True)

            month_index, n_months = _build_month_index(fold_ts)
            gate_result = ConsistencyGate(oos_params).evaluate_series(
                fold_series, month_index, n_months
            )
            lam = is_rate * float(n_months)
            fold_results.append(FoldResult(
                fold_idx=i, n_rows=end - start, gate_result=gate_result,
                indeterminate=bool(lam < MIN_FOLD_LAMBDA), lam=round(lam, 4),
            ))

        testable = [f for f in fold_results if not f.indeterminate]
        n_passed = sum(f.passed for f in testable)
        if not testable:
            # Inconclusive, not failed.  Every fold is the same length by
            # construction (`n_oos // n_splits`), so "too short" is never a
            # property of one candidate's fold — it is a property of the
            # configuration, and blaming the candidate for it would turn a
            # window problem into a verdict.
            return ValidationResult(
                n_folds=len(fold_results), n_passed=0, n_testable=0,
                pass_rate=float("nan"), passed=None, fold_results=fold_results,
            )
        pass_rate = n_passed / len(testable)
        return ValidationResult(
            n_folds=len(fold_results),
            n_passed=n_passed,
            n_testable=len(testable),
            pass_rate=pass_rate,
            passed=pass_rate >= wf.min_pass_rate,
            fold_results=fold_results,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

#: Smallest expected episode count that makes a walk-forward fold *testable*.
#:
#: Under the null "the candidate keeps its in-sample rate", the probability of
#: an empty fold is ``e**-lambda``; at ``lambda = 3`` that is 5 %.  Below it, a
#: fold that saw nothing is compatible with a healthy candidate more often than
#: the 5 % convention the rest of the plan uses — so the fold is measuring its
#: own brevity, not the candidate's stability, and it is excluded from the
#: denominator instead of counted as a failure (F1, #177).
MIN_FOLD_LAMBDA: float = 3.0

# Maximum rolling window across all transforms; used as IS context size for
# OOS apply() calls to avoid warmup NaN at the start of each fold.
_MAX_CONTEXT_BARS: int = 168

def _infer_timestamp_unit(series: pd.Series) -> str:
    """Infer the Unix timestamp unit from the median value of a numeric series.

    Boundaries are chosen so that any timestamp between year 2001 and 2286
    maps to exactly one unit bucket.

    Parameters
    ----------
    series : pd.Series
        Numeric column whose values are Unix timestamps.

    Returns
    -------
    str
        One of ``"s"``, ``"ms"``, ``"us"``, ``"ns"``.
    """
    median_val = float(series.median())
    if median_val < 1e10:
        return "s"
    if median_val < 1e13:
        return "ms"
    if median_val < 1e16:
        return "us"
    return "ns"


def raw_event_to_candidate(
    ev: RawEvent,
    idx: int,
    timestamps: pd.Series,
    *,
    timestamp_col: str,
    gate_params: Optional[GateParams],
) -> EventCandidate:
    """Promote a passing ``RawEvent`` to an ``EventCandidate``.

    Extracts the component list (handling the AND-composition case where
    components are stored in the ``components`` field), computes the
    zero-months statistic, aggregates all stats into an ``ActivationStats``
    object, and constructs the final ``EventCandidate``.

    A module-level free function (not a method) so it can be called both by
    ``EventDiscovery._to_candidate`` (its original use, M1's own Step 5) and
    by a composition stage running outside ``EventDiscovery`` entirely — e.g.
    a grade-guided composer that runs after Alpha Discovery's first pass and
    needs to promote its own newly-composed ``RawEvent``s to fresh
    ``EventCandidate``s, with brand-new ``event_id``s never inherited from
    the pre-composition candidates (issue #254).

    Parameters
    ----------
    ev : RawEvent
        A passing event (``gate_result.passed == True``).
    idx : int
        Sequential index within the caller's own candidate list, used to
        produce a unique event ID suffix.
    timestamps : pd.Series
        Datetime series needed for zero-month counting.
    timestamp_col : str
        Name to give the resulting ``EventCandidate.event_series``'s
        ``DatetimeIndex``. On ``EventDiscovery``, this is
        ``self.config.timestamp_col``.
    gate_params : GateParams or None
        Stored on the resulting ``EventCandidate.gate_params`` so
        ``update_event()`` can re-evaluate ``consistency_gate.passed`` on new
        data later without needing the original config. On
        ``EventDiscovery``, this is ``self.config.gate_params``.

    Returns
    -------
    EventCandidate
    """
    g = ev.gate_result  # always set after gate.filter / composer.compose

    # Retrieve actual components list
    comp = ev.component
    if comp.transform == "and_composition":
        components: list[EventComponent] = comp.components if comp.components else [comp]
    else:
        components = [comp]

    zero_months = _count_zero_months(ev.series, timestamps)

    stats = ActivationStats(
        n_activations=g.n_activations if g else 0,
        n_active_months=g.n_active_months if g else 0,
        zero_months=zero_months,
        max_monthly_share=g.max_monthly_share if g else float("nan"),
        mean_tpm=g.mean_tpm if g else float("nan"),
        index_of_dispersion=g.index_of_dispersion if g else float("nan"),
        n_episodes=g.n_episodes if g else 0,
        episode_index_of_dispersion=g.episode_index_of_dispersion if g else float("nan"),
        n_eff=g.n_eff if g else float("nan"),
    )

    # Attach a DatetimeIndex so callers can call .resample() directly.  One
    # index object per timestamps/name is shared by every candidate (it used
    # to be rebuilt per candidate: ~n_bars * 8 bytes each, gigabytes across a
    # large pool, for identical values).
    dt_index = _shared_dt_index(timestamps, timestamp_col)
    cand = EventCandidate(
        event_id=_make_event_id(components, idx),
        status="CANDIDATE",
        components=components,
        expression=comp.expression,
        activation_stats=stats,
        consistency_gate=g,
        event_series=None,
        gate_params=gate_params,
    )
    packed = ev.__dict__.get(RawEvent.__dict__["series"].slot)
    if isinstance(packed, _PackedActivation) and len(packed.codes) == len(dt_index):
        EventCandidate.__dict__["event_series"].set_packed(cand, packed.codes, dt_index, packed.name)
    else:
        series_dt = ev.series.copy()
        series_dt.index = dt_index
        cand.event_series = series_dt
    return cand


_DT_INDEX_CACHE: list = []  # [(timestamps object, name, DatetimeIndex)] — one entry


def _shared_dt_index(timestamps: pd.Series, name) -> pd.DatetimeIndex:
    """``pd.DatetimeIndex(timestamps.values, name=name)``, built once per
    timestamps object and name and shared (immutable) by every candidate."""
    if _DT_INDEX_CACHE:
        src, nm, idx = _DT_INDEX_CACHE[0]
        if src is timestamps and nm == name and len(idx) == len(timestamps):
            return idx
    idx = pd.DatetimeIndex(timestamps.values, name=name)
    _DT_INDEX_CACHE[:] = [(timestamps, name, idx)]
    return idx


def _count_zero_months(series: pd.Series, timestamps: pd.Series) -> int:
    """Count calendar months in which the event never fired.

    Fills the full date range (from first to last timestamp) with zeros so
    that months that are completely absent from the activation series are
    counted correctly.  A month is "zero" if its activation count is 0.

    Parameters
    ----------
    series : pd.Series
        Boolean (0/1/NaN) event series.
    timestamps : pd.Series
        Datetime series aligned to ``series``.

    Returns
    -------
    int
        Number of calendar months with zero activations.
    """
    # Month of every row, from the series' own DatetimeIndex when it has one
    # (event_series carries it from the pipeline), else from `timestamps`.
    # The per-row month ordinals are computed once per source object and
    # reused across candidates; counting is a bincount over the full
    # first..last month span, so months absent from the data count as zero.
    src = series.index if isinstance(series.index, pd.DatetimeIndex) else timestamps
    ords = _month_ordinals(src)
    valid = ords != _NAT_ORD
    if not valid.any():
        return 0
    v = np.asarray(series, dtype=float)
    active = ((v != 0.0) & ~np.isnan(v))[valid]
    o = ords[valid]
    lo = int(o.min())
    counts = np.bincount(o - lo, weights=active.astype(np.float64),
                         minlength=int(o.max()) - lo + 1)
    return int((counts == 0).sum())


_NAT_ORD = np.iinfo(np.int64).min
_MONTH_ORD_CACHE: list = []  # [(source object, ordinals)] — one entry


def _month_ordinals(src) -> np.ndarray:
    """Per-row ``Period("M")`` ordinals of a DatetimeIndex / datetime Series
    (NaT → ``_NAT_ORD``), cached on the identity of ``src``."""
    if (_MONTH_ORD_CACHE and _MONTH_ORD_CACHE[0][0] is src
            and len(_MONTH_ORD_CACHE[0][1]) == len(src)):
        return _MONTH_ORD_CACHE[0][1]
    idx = src if isinstance(src, pd.DatetimeIndex) else pd.DatetimeIndex(np.asarray(src))
    ords = np.asarray(idx.to_period("M").asi8, dtype=np.int64)
    _MONTH_ORD_CACHE[:] = [(src, ords)]
    return ords


def _make_event_id(components: list[EventComponent], idx: int) -> str:
    """Build a human-readable event ID string.

    Format: ``EVT-{source_feature}-{transform_abbrs}-{idx:04d}``

    The source feature is taken from the first component and truncated to
    20 characters.  Transform abbreviations are joined with ``x``
    (e.g. ``PRxZS`` for a pctrank × zscore AND composition).

    Parameters
    ----------
    components : list[EventComponent]
        Component list (length 1 for simple events, 2-3 for AND compositions).
    idx : int
        Sequential index suffix for uniqueness.

    Returns
    -------
    str
        Event ID string, e.g. ``"EVT-close_rsi_25-PR-0042"``.
    """
    if not components:
        return f"EVT-{idx:05d}"
    _abbr = {
        "identity": "ID",
        "rolling_pctrank": "PR",
        "rolling_zscore": "ZS",
        "delta": "DL",
        "binary_native": "BN",
        "categorical_onehot": "OH",
        "and_composition": "AND",
    }
    parts = [_abbr.get(c.transform, c.transform[:3].upper()) for c in components]
    feature = components[0].source_feature[:20].replace(" ", "_")
    transform_str = "x".join(parts)
    return f"EVT-{feature}-{transform_str}-{idx:04d}"



# ---------------------------------------------------------------------------
# Per-feature transform → generate → gate (shared by the sequential path and
# the parallel workers)
# ---------------------------------------------------------------------------

_MIN_COLUMNS_PER_WORKER = 8
_ED_WORKER: Optional[dict] = None


def _transform_column(transformer, df: pd.DataFrame, col: str, meta):
    """``TransformLayer.transform_all`` for one column (same call, same order)."""
    return transformer.transform_one(
        df[col], col, meta.is_scale_free,
        feature_params=meta.params,
        source_cols=meta.source_cols,
        allowed_transforms=getattr(meta, "transforms", None),
    )


def _encode_activation(series: pd.Series):
    """Compact a {0, 1, NaN} activation for transfer: int8 codes (-1 = NaN).

    Falls back to the series itself if it holds any other value, so the
    decoded series is always identical to the original.
    """
    v = np.asarray(series, dtype=float)
    nan = np.isnan(v)
    if not np.all(nan | (v == 0.0) | (v == 1.0)):
        return series
    codes = v.astype(np.int8, copy=True) if not nan.any() else np.where(nan, 0, v).astype(np.int8)
    codes[nan] = -1
    return ("int8", codes, series.dtype.str, series.name)


def _restore_activation(ev, index: pd.Index) -> None:
    """Re-attach a worker-encoded activation to ``ev`` in packed form, with
    this process's index (no intermediate float Series)."""
    enc = ev.series
    if isinstance(enc, tuple) and np.dtype(enc[2]) == np.float64:
        RawEvent.__dict__["series"].set_packed(ev, enc[1], index, enc[3])
    else:
        ev.series = _decode_activation(enc, index)
        pack_raw_event(ev)


def _decode_activation(enc, index: pd.Index) -> pd.Series:
    if not isinstance(enc, tuple):
        return enc
    _, codes, dtype, name = enc
    v = codes.astype(np.dtype(dtype))
    v[codes == -1] = np.nan
    return pd.Series(v, index=index, name=name)


def _ed_worker_init(df, derived_meta, gate_params, month_index, n_total_months, ts_col) -> None:
    global _ED_WORKER
    _ED_WORKER = dict(
        df=df, meta=derived_meta, gate=ConsistencyGate(gate_params),
        month_index=month_index, n_total_months=n_total_months, ts_col=ts_col,
        transformer=TransformLayer(), ev_gen=EventGenerator(),
    )


def _ed_worker_column(col: str):
    """Transform, generate and gate one feature column; return its passing
    events (activation compressed) and every event's ``GateResult``."""
    w = _ED_WORKER
    passing, results = [], []
    for ts in _transform_column(w["transformer"], w["df"], col, w["meta"][col]):
        for ev in w["ev_gen"].generate_from_transformed(ts, ts_col=w["ts_col"]):
            r = w["gate"].evaluate_series(ev.series, w["month_index"], w["n_total_months"])
            ev.gate_result = r
            results.append(r)
            if r.passed:
                ev.series = _encode_activation(ev.series)
                passing.append(ev)
    return passing, results
