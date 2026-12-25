"""Grade-guided pairing/composition (issue #254, Phases 2 and 4).

Replaces M1's purely structural AND-pairing criterion (tpm, dispersion,
``transform_key``) with the A-D letter grade Alpha Discovery's first pass
already assigns to each 1D event — empirically a much stronger pairing
signal than structural correlation (see the issue's own AMZN 1D experiment:
122 PARTIAL-EDGE/EDGE contracts vs. 5 from structural pairing on the same
data).

Pairing scheme: same grade first (``A_same``, ``B_same``, ``C_same``), then
adjacent grade, both read off ``GradePairingConfig.adjacency`` (default
A<->{A,B}, B<->{B,C}, C<->{C,D}). ``X_same`` is composed only when ``X`` is
listed in its own row (issue #325): D has no row by default, so it is never a
root and there is no ``D_same`` — D is only ever reached as C's partner.

Each grade stratum is composed via its **own, independent**
``ANDComposer.compose()`` call (one call per ``(stratum_key, grade_set)``
from :func:`_enumerate_strata`), rather than one shared call across the
whole pool with a stratify hook approximating fairness through round-robin
interleaving. Two problems measured on a real pipeline run (DAAX 1H,
``docs/analysis/exhaustive_and_composition_coverage_proposal.md``) motivate
this:

* **Cross-process non-determinism.** ``ANDComposer``'s own pair/triple
  traversal shuffle uses a fixed seed (issue #230), which only guarantees
  reproducibility *given* a fixed pool order — and the pool's incoming
  order depended on ``FeatureGenerator``'s internal ``set()`` iteration,
  hash-seed-randomized per Python process (fixed at the source by #323). Two
  identical runs of the same config on the same data produced two
  different "best" composed rules purely because the process restarted.
  Sorting the pool by a canonical key (``RawEvent.component.expression``,
  a deterministic string) before any further processing removes this
  dependency entirely — same input, same output, independent of process.
* **Selection diversity collapses without an explicit constraint.** A
  shared cap across a stratify-keyed round-robin lets whichever
  feature-pair combinations happen to be visited first (or score best,
  if ranked) dominate — measured: a plain merit ranking (tpm-closeness +
  low dispersion + episode count) kept only 49/303 distinct
  source-feature-pair combinations (16%) versus 149/303 (49%) from random
  sampling of the same size, the same "single dominant component" failure
  mode issue #230 already had to fix once for the raw pair-index shuffle.
  Stratifying **within** each grade stratum's own ``compose()`` call by
  ``(source_feature_a, source_feature_b)`` — through
  ``ANDComposer.compose()``'s ``pair_strata_fn`` hook —
  fixes this the same way #230 fixed root-index domination: round-robin
  across feature-pair groups before the per-stratum cap is reached, so a
  single feature combination's threshold variants can no longer crowd out
  every other combination. Measured with the deduplication in place: 231
  /276 distinct feature-pair combinations (84%) at comparable or better
  quality (dispersion 0.673 vs 0.987 for the random baseline).

One more refinement falls out of the same measurements for free: grades
``A``/``B`` are rare by construction (the letter grade is a strict ranking,
and A/B are the top of it), so any stratum rooted only in
``GradePairingConfig.exhaustive_grades`` (default ``{A, B}``) has, in
practice, far fewer admissible pairs than the cap — "exhaustive" for those
strata costs nothing extra; it's what ``min(cap, available)`` already gives
once each stratum gets its own independent budget instead of sharing one
global cap. The strata that actually need sampling (anything touching C or
D — D-D pairs alone were 97.6% of the admissible pair space measured on
DAAX, before #325 stopped composing them by default) get ``per_stratum_pair_cap``/``per_stratum_triple_cap`` as before, now
combined with the feature-pair stratification above.

That "far fewer than the cap" held on DAAX but not on 1H crypto tables: there
``B`` is ~20 % of the graded pool and ``B_same`` admits 10^4–10^5 pairs, so
``exhaustive_safety_cap`` is what actually bounds it (see that field).

See ``docs/analysis/exhaustive_and_composition_coverage_proposal.md`` for
the full empirical writeup this design is based on.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..alpha_discovery.models import AlphaContract
from ..event_discovery.and_composer import ANDComposer, raw_event_from_candidate
from ..event_discovery.consistency_gate import ConsistencyGate
from ..event_discovery.discovery import raw_event_to_candidate
from ..event_discovery.models import EventCandidate, RawEvent
from ..event_discovery.pair_windows import PairStrata

__all__ = ["GradePairingConfig", "grade_guided_compose"]


@dataclass
class GradePairingConfig:
    """Policy for :func:`grade_guided_compose`.

    Attributes
    ----------
    max_components : int
        ``2`` (default) composes pairs only; ``3`` also composes triples
        (issue #254 Phase 4) — a triple is composed only if each of its
        three pairs is allowed by ``adjacency`` (issue #326). Passed
        straight through to ``ANDComposer.compose()``.
    adjacency : dict[str, tuple[str, ...]]
        For each root grade, which grades (including itself) it may pair
        with. Default ``{"A": ("A","B"), "B": ("B","C"), "C": ("C","D")}`` —
        the scheme the issue's own experiment used. Symmetric: an ``(X, Y)``
        pair is allowed whenever ``Y`` is listed under ``X`` *or* ``X`` is
        listed under ``Y`` (so ``"B": ("B","C")`` alone is enough to also
        allow an A-graded event to pair with B, via A's own entry).

        Same-grade pairs follow the same rule (issue #325): ``X_same`` is
        composed only if ``X`` appears in its own row, so ``{"A": ("B",)}``
        composes A-B but not A-A. The default has no ``"D"`` row, hence no
        D-D pairs; add ``"D": ("D",)`` to compose them. A stratum's pairs are
        counted in full whatever the cap is, so a large grade costs time
        (~10 s for the 42 million D-D pairs of a daily BTCEUR table) but not
        memory: they are read in windows, never listed at once (issue #327).

        Triples follow from pairs (issue #326): all three must be allowed.
        The default therefore composes C-C-D but not C-D-D, which contains a
        D-D pair.
    per_stratum_pair_cap : int
        Maximum pairs composed from a single grade stratum (e.g. ``B_C``),
        applied independently per stratum — a stratum's budget is never
        shared with, or reduced by, any other stratum's population. Ignored
        for a stratum whose grades are all in ``exhaustive_grades`` (see
        below). Default ``100``.
    per_stratum_triple_cap : int
        Same, for triples (only relevant when ``max_components >= 3``).
        Default ``50``.
    include_singles_in_pass2 : bool
        Whether the caller (``forge()``'s two-pass orchestration, Phase 3)
        should pool the original 1D candidates alongside the composed ones
        for Alpha Discovery's second pass, matching today's implicit
        ``all_passing = passing_single + passing_composed`` in M1's own
        Step 5. Not read by :func:`grade_guided_compose` itself — it always
        returns only the newly composed candidates; this flag is here so
        the whole two-pass policy lives in one config object. Default
        ``True``.
    max_constituent_jaccard : float or None
        Forwarded to ``ANDComposer.compose()`` — see its own docstring.
        Default ``None`` (disabled).
    exhaustive_grades : frozenset[str]
        A stratum whose grade set is a subset of this (default ``{"A",
        "B"}``) is composed without a pair/triple cap (bounded only by
        ``exhaustive_safety_cap``, never by ``per_stratum_pair_cap``) — see
        the module docstring.  On large 1H pools ``B_same`` can exceed
        that bound, which then samples it with the same feature-pair
        stratification as the capped strata.
    exhaustive_safety_cap : int
        Upper bound applied to a stratum in ``exhaustive_grades`` instead of
        ``per_stratum_pair_cap``/``per_stratum_triple_cap``.  On 1H crypto
        tables (~6,000 graded singles) ``B`` is not rare: ``B_same`` admits
        12,769 gate-passing pairs on ADAUSDC and 241,040 on DOGEUSDC, and
        that stratum yields most of the rules surviving a held-out year — so
        this cap does bind, and its value is a cost/coverage trade-off: each
        extra 10,000 composed candidates costs roughly 4–5 minutes of Alpha /
        Rule Discovery at ``n_jobs=4`` and a few hundred MB.  Default
        ``20000`` (was ``5000``; see
        ``examples/output/and_composer_cap_experiment.md``).
    """

    max_components: int = 2
    adjacency: Dict[str, Tuple[str, ...]] = field(
        default_factory=lambda: {"A": ("A", "B"), "B": ("B", "C"), "C": ("C", "D")}
    )
    per_stratum_pair_cap: int = 100
    per_stratum_triple_cap: int = 50
    include_singles_in_pass2: bool = True
    max_constituent_jaccard: Optional[float] = None
    exhaustive_grades: FrozenSet[str] = field(default_factory=lambda: frozenset({"A", "B"}))
    exhaustive_safety_cap: int = 20000


def _pair_allowed(config: "GradePairingConfig", g1: str, g2: str) -> bool:
    """May grades ``g1`` and ``g2`` be composed together?  True when either
    lists the other in its ``config.adjacency`` row."""
    return g2 in config.adjacency.get(g1, ()) or g1 in config.adjacency.get(g2, ())


def _enumerate_strata(
    config: GradePairingConfig, grades_present: set,
) -> List[Tuple[str, FrozenSet[str]]]:
    """List every ``(stratum_key, grade_set)`` reachable from the grades
    actually present in this pool: same-grade for each grade listed in its
    own ``config.adjacency`` row (#325), plus adjacent-grade pairs per
    ``config.adjacency``.

    One entry here becomes one independent ``ANDComposer.compose()`` call
    in :func:`grade_guided_compose` — see the module docstring for why
    "independent" (rather than one shared call with a grade-keyed
    stratify hook) is the fix, not just a refactor.
    """
    strata: List[Tuple[str, FrozenSet[str]]] = []
    presents = sorted(grades_present)
    for g in presents:
        if _pair_allowed(config, g, g):
            strata.append((f"{g}_same", frozenset({g})))
    for i, g1 in enumerate(presents):
        for g2 in presents[i + 1:]:
            if _pair_allowed(config, g1, g2):
                strata.append((f"{g1}_{g2}", frozenset({g1, g2})))
    return strata


def _describe_strata(
    config: GradePairingConfig, contracts: List[AlphaContract],
) -> str:
    """One-line summary of what will be composed: grade counts, strata, and
    the grades present that get no same-grade pairs (#325)."""
    counts = Counter(
        c.alpha_score.grade for c in contracts
        if c.alpha_score is not None and c.alpha_score.grade
    )
    strata = [key for key, _ in _enumerate_strata(config, set(counts))]
    unpaired = [g for g in sorted(counts) if f"{g}_same" not in strata]
    msg = (
        "grades " + (", ".join(f"{g}={counts[g]}" for g in sorted(counts)) or "none")
        + "; strata " + (", ".join(strata) or "none")
    )
    if unpaired:
        msg += (
            "; no same-grade pairs for " + ", ".join(unpaired)
            + " (not listed in its own adjacency row)"
        )
    return msg


def _third_grades(
    config: "GradePairingConfig", grades: FrozenSet[str], grades_present: set,
) -> FrozenSet[str]:
    """Grades a triple's third component may have, given the grades of its
    seed pair: those allowed with *both* of them (issue #326), so that all
    three pairs of a composed triple are allowed ones.

    Only grades not better than the pair's worse one are listed: the pool is
    ordered by grade and ``ANDComposer`` takes the third component after both
    seeds, so a triple is always seeded on its two best-graded components.
    """
    return frozenset(
        g for g in grades_present
        if g >= max(grades) and all(_pair_allowed(config, g, other) for other in grades)
    )


def grade_guided_compose(
    candidates: List[EventCandidate],
    contracts: List[AlphaContract],
    timestamps: pd.Series,
    config: GradePairingConfig,
    gate: ConsistencyGate,
) -> List[EventCandidate]:
    """Compose pairs (and, at ``max_components=3``, triples) guided by grade.

    Reads each candidate's A-D grade off ``contracts`` (matched by
    ``AlphaContract.event_candidate_id == EventCandidate.event_id`` —
    ``contracts`` is expected to be Alpha Discovery's *first-pass* output,
    i.e. every candidate it graded, not only ``.promoted_contracts()``: an
    "undetermined direction" event still carries a usable
    ``alpha_score.grade``), sorts the resulting pool by a canonical key
    (deterministic across processes — see the module docstring), and runs
    one independent ``ANDComposer.compose()`` call per grade stratum
    (:func:`_enumerate_strata`). Within each stratum's own call, pairs are
    additionally stratified by their two source features
    (``ANDComposer.compose()``'s ``pair_strata_fn`` hook) so the
    per-stratum cap is spent across distinct feature combinations before a
    single combination's threshold variants can dominate it — the same
    round-robin-over-concatenation fix issue #230 made for the raw pair
    index shuffle, applied one level up. At ``max_components >= 3`` each
    stratum's own call also gets a ``triple_third_filter`` constraining the
    third component to grades allowed with both seeds (#254 Phase 4, #326).

    A stratum whose grades are all in ``config.exhaustive_grades`` (default
    ``{"A", "B"}``) is composed without ``per_stratum_pair_cap`` /
    ``per_stratum_triple_cap`` (bounded only by ``exhaustive_safety_cap``)
    — see the module docstring for why this is cheap in practice.

    Returned candidates are fresh: new ``event_id``s from
    ``raw_event_to_candidate`` (Phase 1, #254), never inheriting the grade,
    target, or any other Alpha Discovery pass-1 state from their
    constituents — the caller's second Alpha Discovery pass derives their
    target from scratch, per the issue's own requirement.

    Parameters
    ----------
    candidates : list[EventCandidate]
        M1's 1D candidate pool (or any single-component candidate list).
        Multi-component (already-composed) candidates are silently skipped
        — composing an already-composed event further is out of scope here.
    contracts : list[AlphaContract]
        Alpha Discovery's first-pass output over ``candidates`` — every
        contract it built, used only to look up
        ``alpha_score.grade`` per ``event_candidate_id``.
    timestamps : pd.Series
        Datetime series aligned to the KPI table rows, as ``ANDComposer
        .compose()``/``raw_event_to_candidate`` require.
    config : GradePairingConfig
        Pairing scheme and budget.
    gate : ConsistencyGate
        Reused from M1 so composed candidates are evaluated against the
        same thresholds as the 1D pool — the same principle
        ``EventDiscovery.run()``'s own Step 5 already follows.

    Returns
    -------
    list[EventCandidate]
        Newly composed candidates only (never the untouched singles —
        pooling those in for a second Alpha Discovery pass is the caller's
        decision, per ``config.include_singles_in_pass2``).
    """
    grade_by_id: Dict[str, str] = {
        c.event_candidate_id: c.alpha_score.grade
        for c in contracts
        if c.alpha_score is not None and c.alpha_score.grade
    }

    raw_events: List[RawEvent] = []
    grade_of: Dict[int, str] = {}
    for cand in candidates:
        grade = grade_by_id.get(cand.event_id)
        if grade is None or len(cand.components) != 1:
            continue
        raw = raw_event_from_candidate(cand)
        raw_events.append(raw)
        grade_of[id(raw)] = grade

    if len(raw_events) < 2:
        return []

    # Canonical order (see module docstring): which pairs get composed must
    # not depend on the order the candidates are passed in.
    raw_events.sort(key=lambda r: r.component.expression)

    by_grade: Dict[str, List[RawEvent]] = defaultdict(list)
    for r in raw_events:
        by_grade[grade_of[id(r)]].append(r)

    composed: List[RawEvent] = []
    for stratum_key, grades in _enumerate_strata(config, set(by_grade)):
        # ANDComposer looks for a triple's third component only within the
        # pool passed to this call, so the pool must extend beyond the
        # stratum's own grades to every grade a third may have (e.g.
        # "A_same" has grades={"A"}, but A-A-B is allowed).
        # Pair formation itself stays restricted to `grades` via
        # pair_strata below, so this extension never lets a
        # mismatched pair (e.g. A-B) slip into the "A_same" stratum's own
        # pair output.
        third_grades = (
            _third_grades(config, grades, set(by_grade))
            if config.max_components >= 3 else frozenset()
        )
        pool_grades = grades | third_grades
        # Sorted: a set of strings iterates in a per-process order (#323), and
        # _third_grades relies on the pool being ordered by grade.
        pool = [r for g in sorted(pool_grades) for r in by_grade[g]]
        if len(pool) < 2:
            continue

        exhaustive = grades.issubset(config.exhaustive_grades)
        pair_cap = config.exhaustive_safety_cap if exhaustive else config.per_stratum_pair_cap
        triple_cap = 0
        if config.max_components >= 3:
            triple_cap = config.exhaustive_safety_cap if exhaustive else config.per_stratum_triple_cap

        def pair_strata(pool_: List[RawEvent], _grades: FrozenSet[str] = grades) -> PairStrata:
            """One side per grade of this stratum (both in it when same-grade:
            other grades in the pool are there only as third components),
            stratified by the pair of source features."""
            names = {nm: k for k, nm in enumerate(
                sorted({r.component.source_feature for r in pool_}))}
            return PairStrata(
                label=np.array([names[r.component.source_feature] for r in pool_]),
                group=np.array([ord(grade_of[id(r)]) for r in pool_]),
                groups=(ord(min(_grades)), ord(max(_grades))),
            )

        def triple_third_filter(
            a: RawEvent, b: RawEvent, c: RawEvent, _allowed: FrozenSet[str] = third_grades,
        ) -> bool:
            # The seed pair (a, b) already matches this stratum's grades.
            return grade_of[id(c)] in _allowed

        composer = ANDComposer(gate)
        composed.extend(composer.compose(
            pool, timestamps,
            # No grade can complete this stratum's pairs: skip the triple search.
            max_components=config.max_components if third_grades else min(config.max_components, 2),
            gate=gate,
            pool_selector=lambda p: p,
            pair_strata_fn=pair_strata,
            max_pairs=pair_cap,
            max_triples=triple_cap,
            triple_third_filter=triple_third_filter if third_grades else None,
            max_constituent_jaccard=config.max_constituent_jaccard,
        ))

    # Safety net: a triple belongs to the one stratum of its two best-graded
    # components, so strata do not overlap; still, never return the same
    # constituent set twice (e.g. two input candidates with one expression).
    seen: set = set()
    deduped: List[RawEvent] = []
    for ev in composed:
        key = frozenset(c.expression for c in ev.component.components)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(ev)

    timestamp_col = (
        candidates[0].event_series.index.name
        if candidates and candidates[0].event_series is not None
        else (timestamps.name or "timestamp")
    )
    return [
        raw_event_to_candidate(
            ev, idx, timestamps,
            timestamp_col=timestamp_col, gate_params=gate.params,
        )
        for idx, ev in enumerate(deduped)
    ]
