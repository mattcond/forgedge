"""Step 4 — Consistency Gate.

Filters events based solely on the temporal distribution of their activations.
No forward return is observed here.

The counting unit is set by ``GateParams.event_counting`` (issue #134).

"episode" mode (default) — counts episodes (consecutive-activation runs):
  1. Rate         — episodes per month ≥ MIN_TPM
  2. Power        — at least MIN_EPISODES episodes
  3. Dispersion   — episode-level Index of Dispersion ≤ a Poisson χ² floor
                    times DISPERSION_MARGIN, so the gate never rejects an
                    event consistent with randomness while still letting a
                    preset's own burstiness tolerance actually bind (#205).
  A persistent multi-bar state no longer inflates the monthly variance.

"bar" mode — historical behaviour, 100% backward compatible:
  1. Rate         — activations per month ≥ MIN_TPM
  2. Dispersion   — per-bar Index of Dispersion ≤ MAX_DISPERSION (no floor)
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..episodes import episode_starts as _episode_starts
from ..unset import is_set
from .models import GateParams, GateResult, RawEvent

# Two-sided 95% normal quantile (z_0.975), used by the "ranged" tpm_mode's
# derived tolerance — see docs/analysis/ranged_tpm_and_market_alignment_proposal.md §2.3.
_Z_95_TWO_SIDED = 1.959964


class ConsistencyGate:
    """Applies the two-criterion temporal consistency filter to event series.

    The gate operates exclusively on the *when* of activations, never on
    *what follows* them.  This is essential to avoid look-ahead bias: the
    gate ensures events are structurally sound before any return-based
    analysis begins.

    Parameters
    ----------
    params : GateParams or None
        Gate configuration.  Defaults to ``GateParams()`` — episode counting,
        min_tpm=0.5, max_dispersion=1.5, min_episodes=10.
    """

    def __init__(self, params: Optional[GateParams] = None):
        self.params = params or GateParams()

    def evaluate(
        self,
        active: np.ndarray,
        period_counts: np.ndarray,
        n_total_months: int,
        month_index: Optional[np.ndarray] = None,
    ) -> GateResult:
        """Evaluate the gate criteria given pre-computed counts.

        The counting unit is selected by ``GateParams.event_counting``.

        ``"bar"`` mode (backward compatible) — two criteria:

        1. **Rate** (``bars / n_months >= min_tpm``).
        2. **Dispersion** (per-bar ``Var/Mean`` of monthly counts
           ``<= max_dispersion``).

        ``"episode"`` mode (default, issue #134) — counts episodes (runs of
        consecutive activations, bridging gaps up to ``episode_gap``):

        1. **Rate** (``episodes / n_months >= min_tpm``).
        2. **Episode power** (``n_episodes >= min_episodes``).
        3. **Episode dispersion** (episode-level ``Var/Mean`` of monthly
           counts ``<= eff_max_dispersion``), where
           ``eff_max_dispersion = dispersion_margin x poisson_floor`` and
           ``poisson_floor = chi2_ppf_095(n_months-1) / (n_months-1)`` — so
           the gate never rejects an event statistically consistent with a
           random process at the observed rate, while a preset's own
           tolerance for burstiness (``dispersion_margin``) still reaches the
           gate instead of being swallowed by the floor (#205).
           ``max_dispersion`` plays no role here — it is a ``"bar"``-mode-only
           field.  A persistent multi-bar state no longer inflates the
           monthly variance.

        ``GateParams.tpm_mode="ranged"`` (episode counting only) replaces
        criterion 1 above with a two-sided band —
        ``min_tpm - tolerance <= episode_tpm <= min_tpm + tolerance`` — so an
        event that fires too *often*, not just too rarely, is also rejected;
        see ``GateParams.tpm_tolerance`` and
        docs/analysis/ranged_tpm_and_market_alignment_proposal.md §2.

        Episode metrics (``n_episodes``, ``episode_index_of_dispersion``,
        ``n_eff``) are reported as diagnostics in both modes whenever
        ``month_index`` is supplied.

        Parameters
        ----------
        active : np.ndarray
            Boolean array (True = activated) of length = n_rows in the dataset.
        period_counts : np.ndarray
            Per-month activation counts, length = n_total_months.
        n_total_months : int
            Total number of calendar months spanned by the dataset.
        month_index : np.ndarray or None
            Per-row month index (as from ``_build_month_index``).  Required to
            compute episode-level monthly metrics; when None the episode ID and
            n_eff are left NaN (the episode dispersion criterion is then
            skipped).

        Returns
        -------
        GateResult
            ``passed=True`` if all criteria are satisfied, else
            ``passed=False`` with ``fail_reason`` describing the first
            failing criterion.
        """
        p = self.params
        n_act = int(active.sum())

        # Diagnostic fields — computed unconditionally for GateResult
        n_active_months = int((period_counts > 0).sum()) if len(period_counts) > 0 else 0
        max_month_count = int(period_counts.max()) if len(period_counts) > 0 and n_act > 0 else 0
        max_conc = max_month_count / n_act if n_act > 0 else float("nan")
        mean_tpm = n_act / n_total_months if n_total_months > 0 else 0.0

        # Per-bar Index of Dispersion: Var(monthly_counts) / Mean(monthly_counts)
        # When n_total_months <= 1 there is no temporal spread to measure;
        # set id_score = 0.0 so the dispersion criterion trivially passes.
        if n_total_months > 1 and n_act > 0:
            mu = float(period_counts.mean())
            var = float(period_counts.var(ddof=1))
            id_score = float(var / mu) if mu > 0 else float("inf")
        else:
            id_score = 0.0

        # Episode metrics — always computed as diagnostics, and used as the
        # gating quantities in "episode" mode.
        episodes = _episode_starts(active, p.episode_gap)
        n_episodes = int(episodes.sum())
        episode_id = float("nan")
        episode_tpm = n_episodes / n_total_months if n_total_months > 0 else 0.0
        n_eff = float("nan")
        if month_index is not None and n_total_months > 1 and n_episodes > 0:
            epi_counts = _count_by_month(episodes, month_index, n_total_months)
            emu = float(epi_counts.mean())
            evar = float(epi_counts.var(ddof=1))
            episode_id = float(evar / emu) if emu > 0 else float("inf")
            # Effective sample size (issue #134): n / ID design effect.
            n_eff = n_episodes / episode_id if episode_id > 0 else float(n_episodes)

        eff_max_dispersion = _eff_max_dispersion(n_total_months, p.dispersion_margin)

        # The pass/fail truth comes from `_gate_pass` — the same function
        # `ANDComposer` calls (batched) on its own candidates, so the two can
        # never silently diverge on what "passing the gate" means (#226).
        # Only the *message* below is local: which criterion to blame first.
        passed = bool(_gate_pass(
            p,
            mean_tpm=mean_tpm, id_score=id_score,
            episode_tpm=episode_tpm, n_episodes=n_episodes, episode_id=episode_id,
            eff_max_dispersion=eff_max_dispersion, n_total_months=n_total_months,
        ))

        fail_reason: Optional[str] = None
        if not passed:
            if p.event_counting == "bar":
                if mean_tpm < p.min_tpm:
                    fail_reason = f"rate: {mean_tpm:.2f} tpm < {p.min_tpm}"
                else:
                    fail_reason = f"dispersion: ID={id_score:.2f} > {p.max_dispersion}"
            elif p.tpm_mode == "ranged":
                tpm_lo, tpm_hi = _tpm_band(p, eff_max_dispersion, n_total_months)
                if n_episodes == 0:
                    fail_reason = "rate: 0 episodes (ranged mode always rejects n_episodes=0)"
                elif not (tpm_lo <= episode_tpm <= tpm_hi):
                    fail_reason = (
                        f"rate: {episode_tpm:.2f} epi/month outside band "
                        f"[{tpm_lo:.2f}, {tpm_hi:.2f}]"
                    )
                elif n_episodes < p.min_episodes:
                    fail_reason = f"episodes: {n_episodes} < {p.min_episodes}"
                else:
                    fail_reason = (
                        f"episode dispersion: ID={episode_id:.2f} > {eff_max_dispersion:.2f}"
                    )
            else:
                if episode_tpm < p.min_tpm:
                    fail_reason = f"rate: {episode_tpm:.2f} epi/month < {p.min_tpm}"
                elif n_episodes < p.min_episodes:
                    fail_reason = f"episodes: {n_episodes} < {p.min_episodes}"
                else:
                    fail_reason = (
                        f"episode dispersion: ID={episode_id:.2f} > {eff_max_dispersion:.2f}"
                    )

        return GateResult(
            passed=passed,
            n_activations=n_act,
            n_active_months=n_active_months,
            max_monthly_share=max_conc,
            mean_tpm=mean_tpm,
            index_of_dispersion=id_score,
            n_episodes=n_episodes,
            episode_index_of_dispersion=episode_id,
            n_eff=n_eff,
            fail_reason=fail_reason,
        )

    def evaluate_series(
        self,
        event_series: pd.Series,
        month_index: np.ndarray,
        n_total_months: int,
    ) -> GateResult:
        """Evaluate the gate from a boolean Series using a pre-computed month index.

        Convenience wrapper around ``evaluate`` that converts the pandas
        Series to a numpy boolean array and accumulates per-month counts
        using the vectorised ``_count_by_month`` helper.  The month index
        is pre-computed once per call to ``filter`` and reused for all events
        to amortise the cost of the ``dt.to_period`` conversion.

        Parameters
        ----------
        event_series : pd.Series
            Boolean (0/1/NaN) event series.
        month_index : np.ndarray
            Integer array mapping each row to its zero-based month index,
            as produced by ``_build_month_index``.
        n_total_months : int
            Total number of calendar months, as returned by
            ``_build_month_index``.

        Returns
        -------
        GateResult
        """
        # NaN → inactive, any non-zero → active (== fillna(0).astype(bool)).
        v = np.asarray(event_series, dtype=float)
        active = (v != 0.0) & ~np.isnan(v)
        period_counts = _count_by_month(active, month_index, n_total_months)
        return self.evaluate(active, period_counts, n_total_months, month_index)

    def filter(
        self,
        events: list[RawEvent],
        timestamps: pd.Series,
    ) -> list[RawEvent]:
        """Apply the gate to all events and return those that pass.

        Builds the month index once from ``timestamps``, then iterates over
        all events calling ``evaluate_series`` on each.  The ``gate_result``
        attribute is set on every event — including those that fail — so
        that downstream diagnostic tools can inspect rejection reasons.

        Parameters
        ----------
        events : list[RawEvent]
            All raw events produced by EventGenerator (Step 3).
        timestamps : pd.Series
            Datetime series aligned to the KPI table rows.

        Returns
        -------
        list[RawEvent]
            Subset of ``events`` for which ``gate_result.passed == True``.
        """
        month_index, n_total_months = _build_month_index(timestamps)
        passing: list[RawEvent] = []
        for ev in events:
            result = self.evaluate_series(ev.series, month_index, n_total_months)
            ev.gate_result = result
            if result.passed:
                passing.append(ev)
        return passing

    def evaluate_and(
        self,
        s1: np.ndarray,
        s2: np.ndarray,
        month_index: np.ndarray,
        n_total_months: int,
    ) -> GateResult:
        """Evaluate the gate on the logical AND of two boolean numpy arrays.

        Used by ANDComposer for fast pair evaluation without constructing a
        pandas Series for the combined signal until the gate is confirmed to
        pass.  The AND is computed at the numpy level before casting to bool
        for ``evaluate``.

        Parameters
        ----------
        s1 : np.ndarray
            First boolean array (dtype bool or uint8).
        s2 : np.ndarray
            Second boolean array (same length as s1).
        month_index : np.ndarray
            Pre-computed month index from ``_build_month_index``.
        n_total_months : int
            Total number of months.

        Returns
        -------
        GateResult
        """
        active = (s1 & s2).astype(bool)
        period_counts = _count_by_month(active, month_index, n_total_months)
        return self.evaluate(active, period_counts, n_total_months, month_index)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _eff_max_dispersion(n_total_months, dispersion_margin):
    """Episode-mode dispersion threshold: Poisson χ² floor × ``dispersion_margin``.

    A pure function of session-level facts (``n_total_months`` is one number
    for an entire gate/compose call, never per-candidate), so it costs
    nothing to call once and share — the point is that both
    :meth:`ConsistencyGate.evaluate` and ``ANDComposer.compose`` (batched)
    read the *same* threshold instead of each deriving their own (#226, the
    tail of #205).  Unread in ``"bar"`` mode, where there is no floor.
    """
    if n_total_months > 1:
        poisson_floor = _chi2_ppf_095(n_total_months - 1) / (n_total_months - 1)
    else:
        poisson_floor = 0.0
    return poisson_floor * dispersion_margin


def _tpm_band(
    params: GateParams, eff_max_dispersion: float, n_total_months: int,
) -> tuple[float, float]:
    """The ``[lo, hi]`` rate band for ``tpm_mode="ranged"`` — ``min_tpm`` is
    the centre, ``tpm_tolerance`` the half-width (see ``GateParams`` and
    docs/analysis/ranged_tpm_and_market_alignment_proposal.md §2.3).

    Left at ``UNSET`` (default), the half-width is derived from the same
    session-level ``eff_max_dispersion`` the burstiness criterion already
    uses, not the event's own ``episode_id`` (§2.4 of the doc: coupling the
    two criteria that way rewards events already borderline on burstiness
    with *more* rate tolerance, the wrong direction for a quality filter).
    Set explicitly, ``tpm_tolerance`` is used verbatim, no statistics
    involved.  The lower bound is clipped at 0 — a rate cannot be negative.
    """
    center = params.min_tpm
    if is_set(params.tpm_tolerance):
        half_width = params.tpm_tolerance
    elif n_total_months > 0:
        sigma = float(np.sqrt(eff_max_dispersion * center / n_total_months))
        half_width = _Z_95_TWO_SIDED * sigma
    else:
        half_width = 0.0
    return max(0.0, center - half_width), center + half_width


def _gate_pass(
    params: GateParams,
    *,
    mean_tpm,
    id_score,
    episode_tpm,
    n_episodes,
    episode_id,
    eff_max_dispersion,
    n_total_months,
):
    """The single source of truth for "does this pass the Consistency Gate".

    Every argument accepts either a Python scalar (the single-event path,
    :meth:`ConsistencyGate.evaluate`) or a numpy array of matching shape
    (``ANDComposer``'s batched pair/triple evaluation) — the comparisons
    below are written so numpy broadcasts them identically either way, so
    there is exactly one implementation of "passing the gate" rather than
    two that a future change to one can silently leave the other behind
    (#226: before this, ``ANDComposer`` re-derived its own bar-only version
    of this decision and never adopted ``"episode"`` mode at all).

    ``episode_id`` may be NaN (episode dispersion not evaluated — no
    ``month_index``, or zero episodes): ``episode_id > eff_max_dispersion``
    is then ``False`` (numpy/Python NaN comparisons are never True), so
    ``~(...)`` is ``True`` — the criterion is skipped, not failed, matching
    :meth:`ConsistencyGate.evaluate`'s original ``episode_id == episode_id``
    NaN guard exactly.

    Parameters
    ----------
    params : GateParams
    mean_tpm, id_score : scalar or np.ndarray
        Per-bar rate and Index of Dispersion — the ``"bar"``-mode criteria.
    episode_tpm, n_episodes, episode_id : scalar or np.ndarray
        Episode-level rate, count and Index of Dispersion — the
        ``"episode"``-mode criteria.
    eff_max_dispersion : float
        From :func:`_eff_max_dispersion` — one value shared by the whole
        batch, not per-candidate.
    n_total_months : int
        One value shared by the whole batch, not per-candidate.  Only read
        when ``params.tpm_mode == "ranged"`` and ``params.tpm_tolerance`` is
        ``UNSET`` (see :func:`_tpm_band`).

    Returns
    -------
    bool or np.ndarray of bool

    Raises
    ------
    ValueError
        If ``params.tpm_mode == "ranged"`` with ``params.event_counting ==
        "bar"`` — the ranged band is defined only for episode counting for
        now (docs/analysis/ranged_tpm_and_market_alignment_proposal.md §2.7).
    """
    if params.tpm_mode == "ranged":
        if params.event_counting == "bar":
            raise ValueError(
                "GateParams.tpm_mode='ranged' is not defined for "
                "event_counting='bar' (see "
                "docs/analysis/ranged_tpm_and_market_alignment_proposal.md §2.7)"
            )
        tpm_lo, tpm_hi = _tpm_band(params, eff_max_dispersion, n_total_months)
        # Structural precondition, not part of the band: a feature that never
        # activates is rejected outright, never "a rate of 0 that happens to
        # round up to the band's clipped-at-zero floor" (§2.3 of the doc).
        rate_ok = (n_episodes > 0) & (episode_tpm >= tpm_lo) & (episode_tpm <= tpm_hi)
        return (
            rate_ok
            & (n_episodes >= params.min_episodes)
            & ~(episode_id > eff_max_dispersion)
        )
    if params.event_counting == "bar":
        return (mean_tpm >= params.min_tpm) & (id_score <= params.max_dispersion)
    return (
        (episode_tpm >= params.min_tpm)
        & (n_episodes >= params.min_episodes)
        & ~(episode_id > eff_max_dispersion)
    )


def _chi2_ppf_095(df: int) -> float:
    """95th-percentile of the chi-square distribution with ``df`` degrees of
    freedom, via the Wilson–Hilferty normal approximation.

    Used for the Poisson-aware dispersion floor (issue #134): under H0 that
    activations follow a random (Poisson) process, ``(n_months-1)·ID`` is
    χ²(n_months-1), so ``chi2_ppf_095(df) / df`` is the largest Index of
    Dispersion still consistent with randomness at α=5%.  scipy is not a
    dependency; the Wilson–Hilferty cube approximation matches
    ``scipy.stats.chi2.ppf(0.95, df)`` to well within 1% for ``df >= 1``.

    Parameters
    ----------
    df : int
        Degrees of freedom (``n_months - 1``).  Values < 1 return 0.0.

    Returns
    -------
    float
        Approximate χ²₀.₉₅ quantile.
    """
    if df < 1:
        return 0.0
    z = 1.6448536269514722  # standard-normal 0.95 quantile
    t = 2.0 / (9.0 * df)
    return df * (1.0 - t + z * np.sqrt(t)) ** 3

def _build_month_index(timestamps: pd.Series) -> tuple[np.ndarray, int]:
    """Map each row to a zero-based integer month index.

    Converts the timestamp series to pandas Period objects (monthly
    frequency) and then to a compact integer array.  The mapping is stable
    across calls for the same dataset, making it safe to pre-compute once
    and reuse for all events.

    NaT timestamps are assigned the sentinel value ``-1`` so they are
    silently skipped by ``_count_by_month`` without raising a KeyError.

    Parameters
    ----------
    timestamps : pd.Series
        Datetime series aligned to the KPI table rows.

    Returns
    -------
    month_index : np.ndarray
        Integer array of shape (n_rows,) where each value is the zero-based
        index of the calendar month for that row, or ``-1`` for NaT rows.
    n_total_months : int
        Total number of distinct calendar months in the dataset.
    """
    periods = timestamps.dt.to_period("M")
    valid_mask = ~periods.isna()
    valid_periods = periods[valid_mask]
    if valid_periods.empty:
        return np.full(len(periods), -1, dtype=np.int32), 0
    unique_months = valid_periods.sort_values().unique()
    month_to_idx = {m: i for i, m in enumerate(unique_months)}
    month_index = np.full(len(periods), -1, dtype=np.int32)
    month_index[valid_mask.values] = [month_to_idx[p] for p in valid_periods]
    return month_index, len(unique_months)


def _count_by_month(
    active: np.ndarray,
    month_index: np.ndarray,
    n_months: int,
) -> np.ndarray:
    """Accumulate per-month activation counts using vectorised numpy scatter-add.

    Uses ``np.add.at`` for an unbuffered in-place addition, which correctly
    handles repeated indices (multiple rows in the same month).  This is
    significantly faster than a pandas ``groupby().sum()`` for large arrays
    because it avoids constructing intermediate Series and Period objects.

    Parameters
    ----------
    active : np.ndarray
        Boolean activation array (dtype bool or uint8).
    month_index : np.ndarray
        Zero-based month index for each row, as returned by
        ``_build_month_index``.
    n_months : int
        Length of the output array (number of distinct months).

    Returns
    -------
    np.ndarray
        Integer array of shape (n_months,) with per-month activation counts.
    """
    counts = np.zeros(n_months, dtype=np.int32)
    valid = month_index >= 0
    if valid.any():
        np.add.at(counts, month_index[valid], active[valid].astype(np.int32))
    return counts


# Keep this for external callers (e.g. discovery.py zero-month counter)
def _monthly_counts(active: pd.Series, timestamps: pd.Series) -> pd.Series:
    """Compute per-month activation counts as a pandas Series (legacy helper).

    Returns a Series indexed by ``pd.Period`` covering every calendar month
    from the first to the last timestamp, with zero fill for inactive months.
    Used by ``EventDiscovery._count_zero_months`` which needs the full
    period range for zero-month counting.

    Parameters
    ----------
    active : pd.Series
        Boolean (0/1) activation series.
    timestamps : pd.Series
        Datetime series aligned to ``active``.

    Returns
    -------
    pd.Series
        Monthly activation counts indexed by ``pd.Period("M")``, with zeros
        for months where the event never fired.
    """
    periods = timestamps.dt.to_period("M")
    # Use positional groupby to avoid index-alignment surprises when `active`
    # carries a DatetimeIndex and `periods` carries a RangeIndex.
    counts = (
        pd.Series(active.values.astype(np.int32))
        .groupby(pd.Series(periods.values))
        .sum()
    )
    p_min, p_max = periods.min(), periods.max()
    if pd.isnull(p_min) or pd.isnull(p_max):
        return pd.Series(dtype=np.int32)
    full_index = pd.period_range(p_min, p_max, freq="M")
    return counts.reindex(full_index, fill_value=0)
