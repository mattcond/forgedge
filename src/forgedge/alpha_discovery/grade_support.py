"""Can the data support the A/B grades of a run?  (issue #340)

A grade compares effect sizes (lift, Cohen's d, IC) with fixed thresholds.  On
few activations those effects are large by chance alone, so A and B come out
as often on candles whose direction is a coin toss as on real ones.  Measured
over 49 real and 167 randomised runs on 1D, 4H and 1H, the A/B share on real
data is ~1x the one on chance below 200 in-sample activations, ~3x between 200
and 800, ~40x above 1,600.

:func:`assess_grade_support` puts next to the grades the three numbers that
tell the two situations apart.  It is a report: no grade, promotion or verdict
depends on it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from . import stats
from .models import AlphaContract

__all__ = ["GradeSupport", "assess_grade_support", "search_p_value"]

#: FDR level of the count of conditions significant across candidates.
_CANDIDATE_FDR_Q = 0.20


def search_p_value(best: Optional[np.ndarray]) -> float:
    """Empirical p of a search from its per-rotation statistic ``S(k)``.

    ``best[0]`` is the real run, ``best[1:]`` every circular shift of the
    events against the returns (see
    :class:`~forgedge.alpha_discovery.rotation_cache.SearchNullAccumulator`).
    """
    if best is None or len(best) == 0 or not np.isfinite(best[0]):
        return float("nan")
    null = best[1:][np.isfinite(best[1:])]
    if null.size == 0:
        return float("nan")
    return (1.0 + float(np.sum(null >= best[0]))) / (1.0 + null.size)


@dataclass(frozen=True)
class GradeSupport:
    """How far the single-event grades of a run can be told from chance.

    Attributes
    ----------
    n_graded : int
        Single events graded (composed pairs are picked by grade, so they are
        not counted).
    n_ab : int
        Of those, how many got A or B.
    n_ab_low : int
        A/B grades resting on fewer than ``min_activations`` in-sample
        activations.
    min_activations : int
        ``AlphaConfig.min_grade_activations``.
    search_p : float
        How often shifting the events in time against the returns yields a best
        result at least as good as the real one.  ``nan`` when the fast
        rotation null did not run.
    n_significant : int
        Conditions significant after correcting for the number of candidates
        tried (Benjamini-Hochberg across candidates at 20%).
    alpha : float
        Level ``search_p`` is compared with.
    """

    n_graded: int
    n_ab: int
    n_ab_low: int
    min_activations: int
    search_p: float
    n_significant: int
    alpha: float = 0.05

    @property
    def weak(self) -> bool:
        """``True`` when the A/B grades cannot be told from chance: the search
        as a whole does not beat its null, or at least half of them rest on too
        few activations.  ``False`` when there is no A/B grade."""
        if self.n_ab == 0:
            return False
        few = self.min_activations > 0 and 2 * self.n_ab_low >= self.n_ab
        return bool(few or (np.isfinite(self.search_p) and self.search_p > self.alpha))

    def describe(self) -> str:
        """One line for the run log."""
        if self.n_ab == 0:
            return f"grade support: no A/B grade among {self.n_graded} single event(s)"
        p = f"{self.search_p:.3f}" if np.isfinite(self.search_p) else "n/a"
        text = f"grade support: {self.n_ab} A/B grade(s) out of {self.n_graded} single event(s)"
        if self.min_activations > 0:
            text += (f", {self.n_ab_low} on fewer than {self.min_activations} "
                     "in-sample activations")
        text += (f"; search p={p}; {self.n_significant} condition(s) significant "
                 "across all candidates")
        if self.weak:
            text += (" — A/B grades are not distinguishable from chance on this data: "
                     "use more history or a lower timeframe, and treat PARTIAL-EDGE "
                     "rules as hypotheses")
        return text


def assess_grade_support(
    contracts: Sequence[AlphaContract],
    min_activations: int,
    search_p: float = float("nan"),
    alpha: float = 0.05,
) -> GradeSupport:
    """Summarise the evidence behind the grades of ``contracts`` (single
    events, i.e. pass 1 under two-pass composition)."""
    graded = [c for c in contracts if c.alpha_score is not None and c.alpha_score.grade]
    ab = [c for c in graded if c.alpha_score.grade in ("A", "B")]
    p = np.array([getattr(c.derived_target, "p_search", float("nan")) for c in contracts], dtype=float)
    p = p[np.isfinite(p)]
    return GradeSupport(
        n_graded=len(graded),
        n_ab=len(ab),
        n_ab_low=sum(c.event_stats.n_activations < min_activations for c in ab),
        min_activations=int(min_activations),
        search_p=float(search_p),
        n_significant=int(stats.benjamini_hochberg(p, _CANDIDATE_FDR_Q).sum()) if p.size else 0,
        alpha=float(alpha),
    )
