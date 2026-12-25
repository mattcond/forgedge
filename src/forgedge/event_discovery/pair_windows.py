"""Stratified pair order with bounded memory (issue #327).

``ANDComposer.compose()`` evaluates pairs in a stratified, shuffled order and
stops at a cap, usually after a tiny fraction of them.  Building that order
from the full list of valid pairs costs ~110 bytes per pair, whatever the cap:
several GB for a stratum of ~9,000 events (42 million pairs).

:func:`iter_stratified_pairs` yields the *same* order — pair by pair, for the
same generator state — without ever holding the full list:

1. **Count.** The pairs are enumerated once in blocks of rows, keeping only
   each stratum's size and first appearance.  That is all the order depends on
   besides the random draws: strata go by first appearance, each is shuffled
   with one permutation of its size, and strata are interleaved round-robin.
2. **Read a window.** The permutations are redrawn from the saved generator
   state, keeping only the next few ranks of each stratum; a second blockwise
   enumeration turns those into pool indices.  One window is all most calls
   consume.
3. **Read on.** If the caller wants more, the cap may never be hit, and one
   enumeration per window would dominate: the pool indices of every pair are
   then kept in a compact table (4 bytes per pair for pools under 65,536
   events), which later windows index directly.  Above ``_TABLE_MAX_PAIRS``
   the table is not built and step 2 is repeated, trading time for memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator, Tuple

import numpy as np

from .models import RawEvent

__all__ = ["PairStrata", "PairValidity", "iter_stratified_pairs", "rechunk"]

_NATIVE_TRANSFORMS = ("binary_native", "categorical_onehot")

# Cells of the (n_pool x n_pool) pair matrix examined at a time.
_BLOCK_CELLS = 500_000

# Pairs held at a time.  The first window covers the usual case (the cap is hit
# early); the next ones grow, since every window costs one more enumeration.
_FIRST_WINDOW = 250_000
_MAX_WINDOW = 4_000_000

# Largest stratum whose pairs may be tabulated after the first window
# (~400 MB at 4 bytes per pair).
_TABLE_MAX_PAIRS = 100_000_000


@dataclass(frozen=True)
class PairStrata:
    """Which pool pairs to compose, and each one's stratum, as per-event codes.

    Attributes
    ----------
    label : np.ndarray
        ``(n_pool,)`` non-negative integer codes.  A pair's stratum is the
        unordered pair of its two labels.
    group : np.ndarray
        ``(n_pool,)`` integer codes selecting which pairs exist at all.
    groups : tuple[int, int]
        A pair is listed only when one side is in ``groups[0]`` and the other
        in ``groups[1]`` (the same group twice: both sides in it).
    """

    label: np.ndarray
    group: np.ndarray
    groups: Tuple[int, int]


def _codes(values: list) -> np.ndarray:
    return np.unique(np.array(values), return_inverse=True)[1].ravel().astype(np.int32)


class PairValidity:
    """Rows of ``and_composer._validity_mask`` on demand, never the full matrix."""

    def __init__(self, pool: list[RawEvent]) -> None:
        comps = [ev.component for ev in pool]
        self.n = len(pool)
        self._source = _codes([c.source_feature for c in comps])
        params = _codes([
            "_".join(f"{k}{v}" for k, v in sorted(c.transform_params.items())) for c in comps
        ])
        transform = _codes([c.transform for c in comps])
        # Same source + transform + params: the AND collapses to one threshold.
        self._slot = np.unique(
            np.stack([self._source, transform, params], axis=1), axis=0, return_inverse=True,
        )[1].ravel().astype(np.int32)
        self._native = np.array([c.transform in _NATIVE_TRANSFORMS for c in comps], dtype=bool)

    def rows(self, start: int, stop: int) -> np.ndarray:
        """Boolean ``(stop - start, n_pool)`` block of the validity matrix."""
        invalid = self._slot[start:stop, None] == self._slot[None, :]
        native = self._native[start:stop]
        if native.any():
            invalid |= (
                native[:, None] & self._native[None, :]
                & (self._source[start:stop, None] == self._source[None, :])
            )
        return ~invalid

    def row(self, i: int) -> np.ndarray:
        return self.rows(i, i + 1)[0]


def _iter_blocks(
    validity: PairValidity, strata: PairStrata,
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Listed pairs ``i < j`` in row-major order, with their stratum id."""
    n = validity.n
    first, second = strata.group == strata.groups[0], strata.group == strata.groups[1]
    label = strata.label.astype(np.int64)
    cols = np.arange(n)
    step = max(1, _BLOCK_CELLS // n)
    for start in range(0, n, step):
        stop = min(n, start + step)
        if not (first[start:stop].any() or second[start:stop].any()):
            continue
        block = validity.rows(start, stop)
        block &= cols[None, :] > cols[start:stop, None]
        block &= (first[start:stop, None] & second[None, :]) | (
            second[start:stop, None] & first[None, :])
        ii, jj = np.nonzero(block)
        if ii.size == 0:
            continue
        ii = (ii + start).astype(np.int32)
        jj = jj.astype(np.int32)
        a, b = label[ii], label[jj]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        yield ii, jj, hi * (hi + 1) // 2 + lo      # triangular index of {a, b}


def iter_stratified_pairs(
    validity: PairValidity,
    strata: PairStrata,
    rng: np.random.Generator,
    shuffle: Callable[[int, np.random.Generator], np.ndarray],
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield ``(ii, jj)`` windows whose concatenation is the stratified order.

    Same order as ``and_composer._stratified_pair_order`` over every valid
    pair.  ``rng`` is left, from the first window on, exactly where drawing
    the whole order would leave it, so what the caller draws next is the same
    however many windows it consumes.
    """
    n_labels = int(strata.label.max()) + 1 if strata.label.size else 0
    n_ids = n_labels * (n_labels + 1) // 2
    sizes = np.zeros(n_ids, dtype=np.int64)
    first_seen = np.full(n_ids, -1, dtype=np.int64)
    total = 0
    for _, _, sid in _iter_blocks(validity, strata):
        ids, first, counts = np.unique(sid, return_index=True, return_counts=True)
        new = sizes[ids] == 0
        first_seen[ids[new]] = total + first[new]
        sizes[ids] += counts
        total += sid.size
    if total == 0:
        return

    present = np.flatnonzero(sizes)
    present = present[np.argsort(first_seen[present], kind="stable")]
    size = sizes[present]                                 # by order of appearance
    rank_of_id = np.full(n_ids, -1, dtype=np.int32)
    rank_of_id[present] = np.arange(present.size, dtype=np.int32)
    del sizes, first_seen
    base = np.concatenate(([0], np.cumsum(size)))
    deepest = int(size.max())

    state = rng.bit_generator.state
    replay = np.random.Generator(type(rng.bit_generator)())
    lo_rank, budget, first_window, table = 0, _FIRST_WINDOW, True, None
    while lo_rank < deepest:
        hi_rank = _window_end(size, lo_rank, deepest, budget)

        # The window's pairs as (stratum, position within stratum) keys.
        replay.bit_generator.state = state
        parts = []
        for s, n_s in enumerate(size.tolist()):
            perm = shuffle(n_s, replay)
            if n_s > lo_rank:
                parts.append(perm[lo_rank:hi_rank] + base[s])
        if first_window:
            rng.bit_generator.state = replay.bit_generator.state
        elif table is None and total <= _TABLE_MAX_PAIRS:
            table = _tabulate(validity, strata, rank_of_id, base)
        keys = np.concatenate(parts)
        lengths = np.clip(size - lo_rank, 0, hi_rank - lo_rank)
        del parts
        # Round-robin: by rank, then by stratum.  Already sorted by stratum,
        # so a stable sort on the rank is enough.
        starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
        rank = np.arange(keys.size) - np.repeat(starts, lengths)
        keys = keys[np.argsort(rank, kind="stable")]
        del rank
        if table is not None:
            yield table[0][keys].astype(np.int32), table[1][keys].astype(np.int32)
        else:
            slot = np.argsort(keys)                       # output slot of sorted keys
            yield _resolve(validity, strata, rank_of_id, base, keys[slot], slot)
        lo_rank, budget, first_window = hi_rank, min(budget * 4, _MAX_WINDOW), False


def _window_end(size: np.ndarray, lo_rank: int, deepest: int, budget: int) -> int:
    """Deepest rank ``r`` such that ranks ``[lo_rank, r)`` hold at most
    ``budget`` pairs (always at least one rank)."""
    done = int(np.minimum(size, lo_rank).sum())
    lo, hi = lo_rank + 1, deepest
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if int(np.minimum(size, mid).sum()) - done <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _iter_keyed_blocks(
    validity: PairValidity, strata: PairStrata, rank_of_id: np.ndarray, base: np.ndarray,
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """``(key, ii, jj)`` blocks, ``key`` strictly increasing within a block:
    a pair's key is its position once pairs are grouped by stratum."""
    seen = np.zeros(base.size - 1, dtype=np.int64)
    for ii, jj, sid in _iter_blocks(validity, strata):
        s = rank_of_id[sid]
        order = np.argsort(s, kind="stable")
        s = s[order]
        run = np.flatnonzero(np.concatenate(([True], s[1:] != s[:-1])))
        length = np.diff(np.append(run, s.size))
        within = np.arange(s.size) - np.repeat(run, length) + seen[s]
        seen[s[run]] += length
        yield base[s] + within, ii[order], jj[order]


def _tabulate(
    validity: PairValidity, strata: PairStrata, rank_of_id: np.ndarray, base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pool indices of every pair, by key."""
    dtype = np.uint16 if validity.n <= np.iinfo(np.uint16).max else np.int32
    table_i = np.empty(int(base[-1]), dtype=dtype)
    table_j = np.empty(int(base[-1]), dtype=dtype)
    for key, ii, jj in _iter_keyed_blocks(validity, strata, rank_of_id, base):
        table_i[key] = ii
        table_j[key] = jj
    return table_i, table_j


def _resolve(
    validity: PairValidity,
    strata: PairStrata,
    rank_of_id: np.ndarray,
    base: np.ndarray,
    keys: np.ndarray,
    slot: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pool indices of the pairs named by the sorted ``keys``."""
    out_i = np.empty(keys.size, dtype=np.int32)
    out_j = np.empty(keys.size, dtype=np.int32)
    for key, ii, jj in _iter_keyed_blocks(validity, strata, rank_of_id, base):
        # Intersect two sorted, duplicate-free arrays.
        at = np.searchsorted(key, keys)
        hit = np.flatnonzero(at < key.size)
        hit = hit[key[at[hit]] == keys[hit]]
        out_i[slot[hit]] = ii[at[hit]]
        out_j[slot[hit]] = jj[at[hit]]
    return out_i, out_j


def rechunk(
    windows: Iterator[Tuple[np.ndarray, np.ndarray]], size: int,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Regroup windows into chunks of exactly ``size`` pairs (last one aside),
    i.e. the chunks a single concatenated array would be cut into."""
    ii = jj = np.empty(0, dtype=np.int32)
    for wi, wj in windows:
        ii, jj = np.concatenate((ii, wi)), np.concatenate((jj, wj))
        n_full = ii.size // size * size
        for k in range(0, n_full, size):
            yield ii[k:k + size], jj[k:k + size]
        ii, jj = ii[n_full:], jj[n_full:]
    if ii.size:
        yield ii, jj
