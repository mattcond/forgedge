"""Bit-packed activation rows for the AND composer.

``ANDComposer.compose`` evaluates up to millions of candidate AND-pairs, each
a full-length 0/1 activation row.  On long histories (tens of thousands of
bars) its cost is dominated by moving those rows through memory — one byte
per bar — not by arithmetic.  Packing 64 bars into one ``uint64`` word cuts
that traffic 8× and turns the per-row reductions into population counts:

* AND of two rows: word-wise ``&``;
* activation count: ``popcount`` summed over words;
* monthly counts: prefix popcounts at each month's first bar (months are
  contiguous blocks of bars in chronological data), masking only the word
  a boundary falls in;
* episode starts (``episodes.episode_starts`` semantics — an activation
  opens an episode when none of the ``gap + 1`` bars before it is active):
  ``gap + 1`` bit shifts with carry across words.

Every quantity is an exact integer, identical to the dense uint8 path; the
composer falls back to that path whenever the packed one does not apply
(non-chronological month index, or ``gap + 1 >= 64``).

Bit layout: bar ``t`` is bit ``t % 64`` of word ``t // 64`` (little-endian
bit order, ``np.packbits(..., bitorder="little")`` viewed as ``<u8``);
padding bits past the last bar are zero and stay zero under ``&`` / shifts.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

_WORD = 64
_HAS_BITWISE_COUNT = hasattr(np, "bitwise_count")
_BYTE_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount(words: np.ndarray) -> np.ndarray:
    """Set bits per ``uint64`` element (same shape, small unsigned dtype)."""
    if _HAS_BITWISE_COUNT:
        return np.bitwise_count(words)
    b = np.ascontiguousarray(words).view(np.uint8).reshape(words.shape + (8,))
    return _BYTE_POPCOUNT[b].sum(axis=-1, dtype=np.uint8)


def pack_rows(mat: np.ndarray) -> np.ndarray:
    """``(K, n)`` 0/1 matrix → ``(K, ceil(n / 64))`` little-endian ``uint64`` words."""
    pb = np.packbits(np.asarray(mat, dtype=bool), axis=1, bitorder="little")
    pad = (-pb.shape[1]) % 8
    if pad:
        pb = np.pad(pb, ((0, 0), (0, pad)))
    return np.ascontiguousarray(pb).view("<u8")


def unpack_row(words: np.ndarray, n: int) -> np.ndarray:
    """One packed row → ``uint8`` 0/1 array of length ``n``."""
    return np.unpackbits(
        np.ascontiguousarray(words).view(np.uint8), bitorder="little"
    )[:n]


def row_counts(words: np.ndarray) -> np.ndarray:
    """Set bits per row of a ``(K, W)`` packed matrix (int64)."""
    return popcount(words).sum(axis=1, dtype=np.int64)


def _shift_prev(words: np.ndarray, s: int) -> np.ndarray:
    """Bit ``t`` of the result = bit ``t - s`` of ``words`` (0 < s < 64)."""
    out = words << np.uint64(s)
    out[:, 1:] |= words[:, :-1] >> np.uint64(_WORD - s)
    return out


def episode_starts_packed(words: np.ndarray, gap: int) -> Optional[np.ndarray]:
    """Packed ``episode_starts``: an activation with no active bar among the
    ``gap + 1`` before it.  ``None`` when ``gap + 1 >= 64`` (caller falls
    back to the dense path)."""
    look = max(int(gap), 0) + 1
    if look >= _WORD:
        return None
    blocked = _shift_prev(words, 1)
    for s in range(2, look + 1):
        blocked |= _shift_prev(words, s)
    np.invert(blocked, out=blocked)
    blocked &= words
    return blocked


class PackedMonthCounter:
    """Monthly set-bit counts of packed rows, for contiguous month blocks.

    ``block_starts[i]`` is the first bar of the ``i``-th month present in
    the data and ``block_months[i]`` its column in the ``n_months`` output;
    months with no bars stay zero.  Returns float64 like the one-hot matmul.
    """

    def __init__(self, block_starts: np.ndarray, block_months: np.ndarray,
                 n_rows: int, n_months: int):
        bounds = np.concatenate([np.asarray(block_starts, dtype=np.int64), [n_rows]])
        self._w = bounds // _WORD
        r = (bounds % _WORD).astype(np.uint64)
        self._mask = (np.uint64(1) << r) - np.uint64(1)      # bits below the boundary
        self._partial = (r != 0)
        self._months = np.asarray(block_months, dtype=np.int64)
        self._n_months = int(n_months)

    def __call__(self, words: np.ndarray) -> np.ndarray:
        K, W = words.shape
        out = np.zeros((K, self._n_months), dtype=np.float64)
        if K == 0:
            return out
        cum = np.zeros((K, W + 1), dtype=np.int64)
        np.cumsum(popcount(words), axis=1, dtype=np.int64, out=cum[:, 1:])
        prefix = cum[:, self._w]                         # bits before each boundary word
        part = np.flatnonzero(self._partial)
        if part.size:
            wcol = self._w[part]
            prefix[:, part] += popcount(words[:, wcol] & self._mask[part]).astype(np.int64)
        out[:, self._months] = np.diff(prefix, axis=1)
        return out
