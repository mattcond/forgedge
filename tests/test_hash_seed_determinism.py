"""``forge()`` must not depend on ``PYTHONHASHSEED``.

Python randomises string hashes per process, so iterating a ``set`` or
``frozenset`` of strings gives a different order in each interpreter.  Two
places let that order reach the results: ``FeatureGenerator`` (order of the
MACD / Bollinger / rolling-range columns) and ``grade_guided_compose`` (order
of the pool of a mixed-grade stratum, hence which pairs its cap keeps).

The hash seed is only read at interpreter startup, so the effect cannot be
reproduced in-process: every test runs the same script once per seed in a
subprocess and compares what each one printed.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import forgedge

_FIXTURE = Path(__file__).parent / "fixtures" / "ADA_1D_TRAIN.parquet"

_FORGE_SCRIPT = """
import hashlib, json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from forgedge import forge
from forgedge.presets import forge_preset

ed, ac, _ = forge_preset("balanced", "1D", asset="ADA")
r = forge(pd.read_parquet(sys.argv[1]), asset="ADA", timeframe="1D",
          event_discovery_config=ed, alpha_config=ac,
          run_rule_discovery=False, run_registry=False, progress=False)
print(json.dumps({
    "n_singles": len(r.grading_candidates),
    "candidates": [
        [c.event_id, c.expression,
         hashlib.md5(np.asarray(c.event_series, dtype=float).tobytes()).hexdigest()]
        for c in r.candidates
    ],
    "rotation_p": [repr(c.rotation_p) for c in r.contracts],
    "null_arrays": {k: [repr(float(x)) for x in v]
                    for k, v in r.calibration.null_arrays.items()},
    "tippett_p": repr(r.calibration.tippett_p),
}))
"""

# Several keys per family: with a single one (as in the ADA fixture) there is
# no order to get wrong.
_FEATURES_SCRIPT = """
import json
import numpy as np, pandas as pd
from forgedge.event_discovery.classifier import TypeClassifier
from forgedge.event_discovery.feature_generator import FeatureGenerator

names = ["close", "high", "low", "open", "volume"]
for f, s in [(5, 35), (8, 17), (12, 26), (19, 39), (24, 52)]:
    names += [f"close_macd_{f:02d}_{s}", f"close_macd_{f:02d}_{s}_signal_09"]
for w in (10, 20, 30, 50, 100):
    names += [f"close_bb_lower_{w}", f"close_bb_upper_{w}",
              f"close_min_{w}", f"close_max_{w}"]
rng = np.random.default_rng(0)
df = pd.DataFrame({n: rng.uniform(1, 2, 60) for n in names})
extended, meta = FeatureGenerator().generate(df, TypeClassifier().fit(df))
print(json.dumps({"columns": list(extended.columns), "meta": list(meta)}))
"""


def _run_per_seed(script: str, *args: str, seeds=("0", "1")) -> list[dict]:
    """Run ``script`` once per hash seed, concurrently; return parsed stdout."""
    package_root = str(Path(forgedge.__file__).parents[1])
    pythonpath = os.pathsep.join(
        p for p in (package_root, os.environ.get("PYTHONPATH")) if p
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", script, *args],
            env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": pythonpath},
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for seed in seeds
    ]
    results = [p.communicate() for p in procs]
    for proc, (_, err) in zip(procs, results):
        assert proc.returncode == 0, err
    return [json.loads(out.splitlines()[-1]) for out, _ in results]


def test_feature_generator_column_order_independent_of_hash_seed():
    a, b = _run_per_seed(_FEATURES_SCRIPT)
    for pattern in (r"ratio_close_macd\d+_\d+_signal", r"bb_pct_b_close_\d+",
                    r"pos_close_range\d+"):
        assert sum(bool(re.fullmatch(pattern, c)) for c in a["columns"]) == 5, (
            f"input must yield several {pattern} features for order to matter"
        )
    assert a == b


def test_forge_candidates_and_null_independent_of_hash_seed():
    a, b = _run_per_seed(_FORGE_SCRIPT, str(_FIXTURE))
    assert len(a["candidates"]) > a["n_singles"], "fixture must produce composed events"
    assert a["null_arrays"], "the fast rotation null must have run"
    assert a["candidates"] == b["candidates"]
    assert a["null_arrays"] == b["null_arrays"]
    assert a["rotation_p"] == b["rotation_p"]
    assert a["tippett_p"] == b["tippett_p"]
