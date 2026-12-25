"""Reuse of the circular-rotation null across Alpha Discovery passes (issue #300).

Alpha Discovery standardises every candidate's excess log-return by a
circular-rotation null (:meth:`AlphaDiscovery._rotation_null`): one FFT
cross-correlation of the activation mask against the in-sample returns,
over every shift at once.  On a ``forge()`` run that FFT used to be computed
up to three times for the same event:

1. in M2 pass 1, for every single candidate;
2. in M2 pass 2, again for the same singles (``include_singles_in_pass2``);
3. in :class:`~forgedge.calibration.FastRotationNull`, for every candidate of
   the pass-2 pool, to keep the per-shift standardised matrix ``z[k, h]``.

This module provides the two pieces that remove the duplicates without
changing any result:

* :class:`RotationNullCache` — the outcome of the per-candidate target
  derivation keyed on everything it depends on (the in-sample activation
  mask, the candidate's horizon set, the per-horizon purge, the derivation
  parameters).  Pass 2 reuses pass 1's result for an identical key.
* :class:`SearchNullAccumulator` — the running per-shift search statistic
  ``S(k) = max_candidates max_h |z[k, h]|`` that ``FastRotationNull``
  computes, updated *during* M2 from the matrix M2 already holds, so the
  third FFT pass disappears.  Only one vector of length ``split`` is kept.

Both are plain objects created by the caller (``forge()``) and handed to the
:class:`~forgedge.alpha_discovery.AlphaDiscovery` instances that should share
them — there is no global state.
"""
from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import Dict, Hashable, Optional, Set, Tuple

import numpy as np

from .models import DerivedTarget


def search_score(boot: np.ndarray, den: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Per-shift search statistic of one candidate: ``max_h |z[k, h]|``.

    ``boot`` is the ``(n, H)`` matrix of per-shift excess log-returns (row 0 =
    the identity shift, i.e. the observed data), ``den`` the matching count of
    active∩valid bars per shift and ``sd`` the per-horizon rotation-null scale
    ``σ_null`` (``nanstd`` of rows ``1..n-1``).  A cell is usable only with at
    least two active∩valid bars, mirroring :meth:`AlphaDiscovery._derive_target`.

    Returns a length-``n`` vector; ``-inf`` where no horizon is usable.  This
    is the single definition shared by the fused M2 path and the standalone
    :class:`~forgedge.calibration.FastRotationNull`.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(sd > 0, boot / sd, np.nan)
        z = np.where(den >= 1.5, z, np.nan)
        return np.max(np.where(np.isfinite(z), np.abs(z), -np.inf), axis=1)


class SearchNullAccumulator:
    """Running ``S(k) = max over candidates of max_h |z[k, h]|``.

    Fed by Alpha Discovery while it evaluates each candidate (see
    ``AlphaDiscovery(search_null=...)``).  ``best[0]`` is the real search's
    best standardised excess and ``best[1:]`` the exact null over every
    non-trivial rotation — the same quantity
    :meth:`FastRotationNull.run <forgedge.calibration.FastRotationNull.run>`
    computes in a separate pass.

    ``covered`` records the cache keys whose contribution is already in
    ``best``: a candidate whose target derivation is served from the
    :class:`RotationNullCache` skips its FFT, which is only correct when its
    (identical) contribution is already counted.

    ``axis`` is the in-sample axis ``(n_bars, split, purge_bars)`` the
    contributions were computed on; a pass on a different axis discards a seed
    (see :meth:`AlphaDiscovery.run`).  ``valid`` turns ``False`` when the
    accumulator cannot vouch for its own max (a seed holding candidates the
    pool never evaluated) — the caller then falls back to the standalone
    :class:`FastRotationNull`.
    """

    def __init__(self) -> None:
        self.best: Optional[np.ndarray] = None
        self.covered: Set[Hashable] = set()
        self.n_used: int = 0
        self.axis: Optional[Tuple[int, int, int]] = None
        self.valid: bool = True
        self._seed_keys: Set[Hashable] = set()
        # Covered keys that counted towards ``n_used`` (active in-sample).
        self.active_keys: Set[Hashable] = set()

    def add(self, key: Optional[Hashable], score: np.ndarray, active_any: bool) -> None:
        """Fold one candidate's per-shift score into the running max."""
        if key is not None:
            if key in self.covered:
                return
            self.covered.add(key)
        if not active_any:
            # FastRotationNull skips events with no IS activation; their score
            # is all ``-inf`` anyway, but they must not count as "used".
            return
        if key is not None:
            self.active_keys.add(key)
        if self.best is None:
            self.best = np.full(score.shape[0], -np.inf)
        if score.shape[0] != self.best.shape[0]:
            raise ValueError("SearchNullAccumulator: score length mismatch")
        np.fmax(self.best, score, out=self.best)
        self.n_used += 1

    def seeded(self) -> "SearchNullAccumulator":
        """A copy to seed the next pass with.

        The next pass must evaluate every candidate this one did (forge's
        pass 2 with ``include_singles_in_pass2=True``); it checks that it did
        and sets ``valid=False`` otherwise.
        """
        acc = SearchNullAccumulator()
        acc.best = None if self.best is None else self.best.copy()
        acc.covered = set(self.covered)
        acc.n_used = self.n_used
        acc.axis = self.axis
        acc.valid = self.valid
        acc._seed_keys = set(self.covered)
        acc.active_keys = set(self.active_keys)
        return acc

    def merge(
        self,
        best: Optional[np.ndarray],
        covered_new: Set[Hashable],
        active_new: Set[Hashable],
    ) -> None:
        """Fold a worker's contribution (parallel Alpha Discovery).

        ``best`` is the worker's running max (which already includes this
        accumulator's state when the worker started), ``covered_new`` /
        ``active_new`` the keys it added.  ``max`` is order-independent and a
        key is counted once however many workers saw it, so the result is
        identical to the sequential run.
        """
        if best is not None:
            if self.best is None:
                self.best = best.copy()
            else:
                np.fmax(self.best, best, out=self.best)
        for k in covered_new:  # set-order: irrelevant
            if k in self.covered:
                continue
            self.covered.add(k)
            if k in active_new:
                self.active_keys.add(k)
                self.n_used += 1

    def reset(self) -> None:
        """Drop every contribution (seed on an incompatible axis)."""
        self.best = None
        self.covered = set()
        self.n_used = 0
        self._seed_keys = set()
        self.active_keys = set()

    @property
    def seed_keys(self) -> Set[Hashable]:
        return self._seed_keys


class RotationNullCache:
    """Per-session cache of derived targets, keyed on what they depend on.

    The derivation of a candidate's target (rotation null, BH over the
    horizon grid, ``h*``, AUC stage, MFE quantile) is a pure function of the
    in-sample activation mask, the in-sample prices, the candidate's horizon
    set, the per-horizon purge and the derivation parameters — never of the
    rest of the candidate pool.  :meth:`key` hashes exactly those inputs, and
    :meth:`bind` ties the cache to one price series and split so a cache
    accidentally reused on another frame is cleared instead of returning
    stale results.

    Stored targets are shallow-copied on the way out: contracts never share a
    :class:`DerivedTarget` instance.
    """

    def __init__(self) -> None:
        self._store: Dict[bytes, DerivedTarget] = {}
        self._context: Optional[Tuple] = None
        self.hits: int = 0
        self.misses: int = 0

    def __len__(self) -> int:
        return len(self._store)

    def bind(self, context: Tuple) -> None:
        """Attach the cache to a price/axis context; clear it on a change."""
        if context != self._context:
            self._store.clear()
            self._context = context

    @staticmethod
    def context_of(close_is: np.ndarray, n_bars: int, split: int) -> Tuple:
        digest = hashlib.blake2b(
            np.ascontiguousarray(close_is, dtype=float).tobytes(), digest_size=16
        ).digest()
        return (int(n_bars), int(split), digest)

    @staticmethod
    def key(
        active_is: np.ndarray,
        horizons,
        purge: Tuple[Tuple[int, int], ...],
        params: Tuple,
    ) -> bytes:
        h = hashlib.blake2b(digest_size=20)
        a = np.asarray(active_is, dtype=bool)
        h.update(np.int64(a.size).tobytes())
        h.update(np.packbits(a).tobytes())
        h.update(repr((tuple(int(x) for x in horizons), purge, params)).encode())
        return h.digest()

    def get(self, key: bytes) -> Optional[DerivedTarget]:
        dt = self._store.get(key)
        if dt is None:
            return None
        self.hits += 1
        return replace(dt)

    def put(self, key: bytes, derived: DerivedTarget) -> None:
        self.misses += 1
        self._store[key] = replace(derived)

    # -- parallel Alpha Discovery: worker deltas -------------------------
    def keys(self) -> Set[bytes]:
        return set(self._store)

    def entries_since(self, before: Set[bytes]) -> Dict[bytes, DerivedTarget]:
        """Entries added after the ``before`` key snapshot (a worker's delta)."""
        return {k: v for k, v in self._store.items() if k not in before}

    def absorb(self, entries: Dict[bytes, DerivedTarget], hits: int, misses: int) -> None:
        """Merge a worker's new entries and counters."""
        for k, v in entries.items():
            self._store.setdefault(k, v)
        self.hits += int(hits)
        self.misses += int(misses)
