"""Tests for the packed (int8) storage of activation series.

``EventCandidate.event_series`` and ``RawEvent.series`` keep their public
behaviour — reading returns a float64 Series equal in values, dtype, index and
name to what was stored — while holding one byte per bar.
"""
from __future__ import annotations

import copy
import dataclasses
import pickle

import numpy as np
import pandas as pd
import pytest

from forgedge.event_discovery.models import (
    EventCandidate,
    EventComponent,
    RawEvent,
    _PackedActivation,
    activation_index,
    pack_raw_event,
    share_activation,
)


def _comp():
    return EventComponent(
        source_feature="f", transform="identity", transform_params={}, transformed_col="c",
        threshold=1.0, threshold_type="x", direction="below", event_type="threshold",
        expression="c < 1",
    )


def _series(n=500, seed=0, name="evt", nan=True, idx=None):
    rng = np.random.default_rng(seed)
    v = (rng.random(n) < 0.2).astype(float)
    if nan:
        v[rng.random(n) < 0.05] = np.nan
    idx = idx if idx is not None else pd.date_range("2022-01-01", periods=n, freq="1h")
    return pd.Series(v, index=idx, name=name)


def _candidate(series):
    from forgedge.event_discovery.models import ActivationStats, GateResult
    return EventCandidate(
        event_id="E1", status="CANDIDATE", components=[_comp()], expression="c < 1",
        activation_stats=ActivationStats(n_activations=1, n_active_months=1, zero_months=0,
                                         max_monthly_share=1.0, mean_tpm=1.0,
                                         index_of_dispersion=0.0),
        consistency_gate=GateResult(passed=True, n_activations=1, n_active_months=1,
                                    max_monthly_share=1.0, mean_tpm=1.0),
        event_series=series,
    )


def test_candidate_roundtrip_identical():
    s = _series()
    c = _candidate(s)
    out = c.event_series
    pd.testing.assert_series_equal(out, s, check_exact=True)
    assert out.index is s.index
    assert isinstance(c.__dict__["_event_series_packed"], _PackedActivation)
    assert c.__dict__["_event_series_packed"].codes.nbytes == len(s)


@pytest.mark.parametrize("value", [
    pd.Series([0.5, 1.0, 0.0]),                    # non-binary: verbatim
    pd.Series([0, 1, 1], dtype="int64"),            # non-float64: verbatim
    pd.Series([True, False]),                       # bool: verbatim
    None,
])
def test_non_packable_stored_verbatim(value):
    c = _candidate(value)
    got = c.event_series
    if value is None:
        assert got is None
    else:
        assert got is value


def test_raw_event_lazy_then_packed():
    s = _series(name=None)
    ev = RawEvent(series=s, component=_comp())
    assert ev.series is s                      # lazy: stored as given
    pack_raw_event(ev)
    pd.testing.assert_series_equal(ev.series, s, check_exact=True)
    assert activation_index(ev) is s.index


def test_share_activation_no_copy():
    s = _series()
    c = _candidate(s)
    ev = RawEvent(series=None, component=_comp())
    share_activation(c, ev)
    assert ev.__dict__["_series_packed"] is c.__dict__["_event_series_packed"]
    pd.testing.assert_series_equal(ev.series, s, check_exact=True)


def test_pickle_copy_replace_asdict():
    s = _series()
    c = _candidate(s)
    for other in (pickle.loads(pickle.dumps(c)), copy.copy(c), copy.deepcopy(c),
                  dataclasses.replace(c, event_id="E2")):
        pd.testing.assert_series_equal(other.event_series, s, check_exact=True)
    pd.testing.assert_series_equal(dataclasses.asdict(c)["event_series"], s, check_exact=True)
    assert "event_series" in [f.name for f in dataclasses.fields(EventCandidate)]


def test_legacy_pickle_layout_still_read():
    # Objects pickled before packing hold the Series in __dict__ under the
    # public name.
    s = _series()
    c = _candidate(None)
    c.__dict__.pop("_event_series_packed")
    c.__dict__["event_series"] = s
    assert c.event_series is s
    c.event_series = s  # re-assignment migrates to the packed slot
    assert "event_series" not in c.__dict__
    pd.testing.assert_series_equal(c.event_series, s, check_exact=True)


def test_packed_codes_are_read_only():
    c = _candidate(_series())
    codes = c.__dict__["_event_series_packed"].codes
    with pytest.raises(ValueError):
        codes[0] = 1


def test_raw_event_to_candidate_shares_one_index():
    from forgedge.event_discovery.discovery import raw_event_to_candidate
    from forgedge.event_discovery.models import GateResult
    n = 300
    ts = pd.Series(pd.date_range("2023-01-01", periods=n, freq="1h"))
    cands = []
    for i in range(5):
        ev = RawEvent(series=_series(n=n, seed=i, idx=pd.RangeIndex(n)), component=_comp(),
                      gate_result=GateResult(passed=True, n_activations=1, n_active_months=1,
                                             max_monthly_share=1.0, mean_tpm=1.0))
        expected = ev.series.copy()
        expected.index = pd.DatetimeIndex(ts.values, name="open_dt")
        if i % 2:
            pack_raw_event(ev)
        c = raw_event_to_candidate(ev, i, ts, timestamp_col="open_dt", gate_params=None)
        pd.testing.assert_series_equal(c.event_series, expected, check_exact=True)
        cands.append(c)
    idxs = {id(activation_index(c)) for c in cands}
    assert len(idxs) == 1
