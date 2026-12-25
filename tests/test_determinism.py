"""``forge()`` must not depend on ``PYTHONHASHSEED`` (#323).

Iterating a ``set`` of strings gives a different order in every process, and
that order used to reach ``event_id`` and the pairs composed under a cap.  Within
one process the order is stable, so the first test compares two processes; the
second one forbids the pattern in the package source.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import forgedge

_PACKAGE = Path(forgedge.__file__).parent

_PIPELINE = '''
import json, sys, warnings
from dataclasses import asdict
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
from forgedge import (AlphaConfig, DiscoveryConfig, RuleDiscoveryConfig, build_features, forge)
from forgedge.composition import GradePairingConfig
from forgedge.event_discovery.models import GateParams
from forgedge.kpi_builder import MultiTimeframeConfig
from forgedge.rule_discovery.models import GridSpec, WalkForwardConfig

rng = np.random.default_rng(5)
n = 540
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
open_ = np.r_[close[0], close[:-1]]
candles = pd.DataFrame({
    "open_dt": pd.date_range("2022-01-01", periods=n, freq="1D"), "open": open_,
    "high": np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.01, n))),
    "low": np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.01, n))),
    "close": close, "volume": rng.uniform(10, 100, n),
})
ind = lambda periods, columns: {"enabled": True, "params": {"periods": periods, "columns": columns}}
bands = {"bollinger_bands": ind([10, 20], ["close"]),
         "min": ind([5, 12], ["close", "high"]), "max": ind([5, 12], ["close", "high"])}
off = {k: {"enabled": False} for k in DISABLED}
kpi = build_features(candles, timestamp_col="open_dt", config={**off, **bands},
                     multi_timeframe=MultiTimeframeConfig("1D", ["1W"], indicators=bands))
r = forge(
    kpi, ticker="SYN", timeframe="1D", n_jobs=1, progress=False, strict=False,
    event_discovery_config=DiscoveryConfig(
        gate_params=GateParams(min_tpm=0.7, dispersion_margin=1.3, min_episodes=3)),
    alpha_config=AlphaConfig(asset="SYN", timeframe="1D", horizon_grid=(1, 3)),
    rule_discovery_config=RuleDiscoveryConfig(
        grid=GridSpec(buy_drop_pct=[0.0], sell_pct=[0.02], target_h=[3], buy_delay_bar=[0]),
        walk_forward=WalkForwardConfig(n_splits=2, reoptimise=False)),
    grade_pairing_config=GradePairingConfig(
        max_components=3, per_stratum_pair_cap=15, per_stratum_triple_cap=5,
        exhaustive_safety_cap=15),
)
print(len(r.candidates), "candidates", len(r.promoted), "promoted", len(r.registry.documents), "documents")
json.dump({
    "candidates": [[c.event_id, c.expression] for c in r.candidates],
    "contracts": [repr(asdict(c)) for c in r.contracts],
    "responses": [[c.alpha_id, resp.verdict, repr(resp.rejection_reasons), repr(resp.validated_rule)]
                  for c, resp in r.rule_responses],
    "registry": [repr(d) for d in r.registry.documents],
}, open(sys.argv[1], "w"))
'''


@pytest.mark.slow
def test_forge_is_identical_across_hash_seeds(tmp_path):
    from forgedge.kpi_builder import INDICATORS

    script = tmp_path / "pipeline.py"
    script.write_text(_PIPELINE.replace("DISABLED", repr(sorted(INDICATORS))))
    procs = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(_PACKAGE.parent),
                   OMP_NUM_THREADS="1")
        procs.append(subprocess.Popen(
            [sys.executable, str(script), str(tmp_path / f"{seed}.json")], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    for p in procs:
        out, _ = p.communicate(timeout=600)
        assert p.returncode == 0, out[-3000:]
    a, b = (json.loads((tmp_path / f"{s}.json").read_text()) for s in ("1", "2"))

    expressions = [e for _, e in a["candidates"]]
    assert {e.count(" AND ") for e in expressions} == {0, 1, 2}, "need singles, pairs, triples"
    for family in ("bb_pct_b_", "pos_", "_SUC1W"):
        assert any(family in e for e in expressions), f"fixture must cover {family}"
    assert a["responses"]
    for key in a:
        assert a[key] == b[key], f"{key} depend on PYTHONHASHSEED"


# ── Static check ─────────────────────────────────────────────────────────

_MARKER = "# set-order: irrelevant"
_SET_METHODS = {"union", "intersection", "difference", "symmetric_difference"}
# Consumers whose result does not depend on the order of their argument.
_ORDER_FREE = {"sorted", "set", "frozenset", "len", "any", "all", "min", "max"}
_ORDERED = {"list", "tuple", "enumerate", "iter", "zip", "map", "filter", "sum", "reversed"}


def _annotated_as_set(annotation):
    return annotation is not None and ast.unparse(annotation).strip("'\"").lower().startswith(
        ("set", "frozenset"))


def _is_set(node, names):
    """Does ``node`` syntactically evaluate to a set?  ``names`` holds the
    variables bound to one and the functions annotated as returning one."""
    if isinstance(node, (ast.Set, ast.SetComp)):
        return True
    if isinstance(node, ast.Call):
        f = node.func
        return (isinstance(f, ast.Name) and (f.id in ("set", "frozenset") or f.id + "()" in names)) or (
            isinstance(f, ast.Attribute) and f.attr in _SET_METHODS)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitOr, ast.BitAnd, ast.Sub, ast.BitXor)):
        return _is_set(node.left, names) or _is_set(node.right, names)
    if isinstance(node, ast.IfExp):
        return _is_set(node.body, names) or _is_set(node.orelse, names)
    return isinstance(node, ast.Name) and node.id in names


def _set_names(function, returning_sets):
    """Names bound to a set in ``function``: by assignment or annotation."""
    names = set(returning_sets)
    for _ in range(2):      # second pass: names assigned from other set names
        for node in ast.walk(function):
            if isinstance(node, ast.Assign) and _is_set(node.value, names):
                names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
            elif isinstance(node, (ast.AnnAssign, ast.arg)) and node.annotation is not None:
                if _annotated_as_set(node.annotation):
                    target = getattr(node, "target", None)
                    names.add(target.id if isinstance(target, ast.Name) else getattr(node, "arg", ""))
    return names


def _ordered_set_iterations(source):
    """Line numbers where the iteration order of a set can leak out."""
    tree, lines, found = ast.parse(source), source.splitlines(), set()
    scopes = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    returning_sets = {f"{f.name}()" for f in scopes if _annotated_as_set(f.returns)}
    for scope in [*scopes, tree]:
        names = _set_names(scope, returning_sets) if scope is not tree else returning_sets
        safe = {
            id(arg) for node in ast.walk(scope)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _ORDER_FREE for arg in node.args
        }
        for node in ast.walk(scope):
            if id(node) in safe:
                continue
            if isinstance(node, (ast.For, ast.AsyncFor)):
                iterated = [node.iter]
            elif isinstance(node, (ast.ListComp, ast.DictComp, ast.GeneratorExp)):
                iterated = [g.iter for g in node.generators]
            elif isinstance(node, ast.Call) and (
                    (isinstance(node.func, ast.Name) and node.func.id in _ORDERED)
                    or (isinstance(node.func, ast.Attribute) and node.func.attr == "join")):
                iterated = node.args
            elif isinstance(node, (ast.List, ast.Tuple)):
                iterated = [e.value for e in node.elts if isinstance(e, ast.Starred)]
            else:
                continue
            for expr in iterated:
                if _is_set(expr, names) and _MARKER not in lines[expr.lineno - 1]:
                    found.add(expr.lineno)
    return sorted(found)


@pytest.mark.parametrize("code,flagged", [
    ("for k in set(a) & set(b): pass", True),
    ("for k in sorted(set(a) & set(b)): pass", False),
    ("def f(a):\n    s = {x for x in a}\n    return [y for y in s]", True),
    ("def f(a):\n    s = {x for x in a}\n    return sorted(y for y in s)", False),
    ("def f(s: Set[str], t):\n    g = s | t if t else s\n    return [x for g_ in g for x in g_]", True),
    ("def g() -> FrozenSet[str]: ...\ndef f(a):\n    b = a | g()\n    return [x for x in b]", True),
    ("def f(a):\n    return ', '.join(set(a))", True),
    ("def f(a):\n    return [*set(a)]", True),
    ("def f(a):\n    return max(set(a)), len(set(a))", False),
    (f"for k in set(a): pass  {_MARKER}", False),
    ("for k in dict(a): pass", False),
])
def test_static_check_detects_the_pattern(code, flagged):
    assert bool(_ordered_set_iterations(code)) is flagged


def test_no_set_iteration_order_in_the_package():
    found = [
        f"{path.relative_to(_PACKAGE.parent)}:{line}"
        for path in sorted(_PACKAGE.rglob("*.py"))
        for line in _ordered_set_iterations(path.read_text(encoding="utf-8"))
    ]
    assert not found, (
        "iterating a set: its order changes from process to process. Wrap it in "
        f"sorted(), or append '{_MARKER}' if the order cannot matter:\n" + "\n".join(found))
