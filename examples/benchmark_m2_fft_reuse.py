"""Benchmark & equivalence check for the M2 rotation-null reuse (issue #300).

Runs ``forge()`` (M0 → M2 + fast rotation null; Rule Discovery and the
registry are skipped) twice on the same KPI table, each in a fresh process:

* ``off`` — the reference path: every candidate's rotation-null FFT is
  recomputed in pass 2, and the search-level null runs as a separate
  :class:`~forgedge.calibration.FastRotationNull` pass;
* ``on``  — the default path: pass 2 reuses pass 1's target derivations
  (:class:`~forgedge.alpha_discovery.rotation_cache.RotationNullCache`) and the
  search-level null is accumulated during M2
  (:class:`~forgedge.alpha_discovery.rotation_cache.SearchNullAccumulator`).

For each it reports wall-clock time, the M2 pass timings and the peak RSS,
then checks that contracts (``t_stat_by_h``, ``p_value_by_h``, ``h*``,
direction, grade), the null array and ``tippett_p`` are identical.

Both children run with the same ``PYTHONHASHSEED`` (default 0): up to 0.4.0
forge's candidate pool depends on Python's string-hash order (fixed by #323),
so runs of those versions are only comparable under the same seed.

Usage
-----
    python examples/benchmark_m2_fft_reuse.py                       # ADA 1D fixture
    python examples/benchmark_m2_fft_reuse.py --data kpi_1h.parquet --timeframe 1H \\
        --preset balanced --override tpm_mode='"ranged"'

``--override key=value`` is forwarded to ``forge_preset()``; the value is a
Python literal.  ``--modes on`` runs only the optimised path.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "ADA_1D_TRAIN.parquet"


def _child(args: argparse.Namespace) -> None:
    import pandas as pd

    from forgedge import forge
    from forgedge.presets import forge_preset

    ff = sys.modules["forgedge.forge"]
    on = args.mode == "on"
    ff._M2_ROTATION_CACHE = on
    ff._FUSE_FAST_NULL = on

    path = Path(args.data)
    kpi = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    overrides = {k: ast.literal_eval(v) for k, v in (o.split("=", 1) for o in args.override)}
    ed_cfg, a_cfg, _ = forge_preset(args.preset, args.timeframe, asset=args.asset, **overrides)

    t0 = time.perf_counter()
    r = forge(
        kpi, asset=args.asset, timeframe=args.timeframe,
        event_discovery_config=ed_cfg, alpha_config=a_cfg,
        run_rule_discovery=False, run_registry=False, progress=args.progress,
    )
    wall = time.perf_counter() - t0
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    def f(x):
        return None if x is None or (isinstance(x, float) and math.isnan(x)) else x

    cal = r.calibration
    out = {
        "mode": args.mode,
        "wall_s": wall,
        "peak_rss_mb": peak_mb,
        "timing": r.composition_timing,
        "n_candidates": len(r.candidates),
        "n_promoted": len(r.promoted),
        "tippett_p": f(cal.tippett_p) if cal else None,
        "real_abs_z": f(cal.real_stats["abs_z"]) if cal else None,
        "null": [f(x) for x in cal.null_arrays["abs_z"]] if cal else None,
        "contracts": [
            {
                "ev": c.event_candidate_id,
                "h": c.derived_target.holding_period_h,
                "dir": c.derived_target.direction,
                "t": {str(k): f(v) for k, v in c.derived_target.t_stat_by_h.items()},
                "p": {str(k): f(v) for k, v in c.derived_target.p_value_by_h.items()},
                "grade": c.alpha_score.grade if c.alpha_score else None,
                "rot_p": f(getattr(c, "rotation_p", None)),
            }
            for c in r.contracts
        ],
    }
    Path(args.out).write_text(json.dumps(out))


def _same(a, b, tol=1e-12) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y, tol) for x, y in zip(a, b))
    return a == b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(_FIXTURE))
    ap.add_argument("--timeframe", default="1D")
    ap.add_argument("--preset", default="balanced")
    ap.add_argument("--asset", default="ASSET")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--modes", default="off,on")
    ap.add_argument("--hash-seed", default="0")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--mode", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.mode:
        _child(args)
        return

    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for mode in args.modes.split(","):
            out = os.path.join(tmp, f"{mode}.json")
            cmd = [sys.executable, __file__, "--mode", mode, "--out", out,
                   "--data", args.data, "--timeframe", args.timeframe,
                   "--preset", args.preset, "--asset", args.asset]
            for o in args.override:
                cmd += ["--override", o]
            if args.progress:
                cmd.append("--progress")
            env = dict(os.environ, PYTHONHASHSEED=args.hash_seed)
            subprocess.run(cmd, check=True, env=env)
            results[mode] = json.loads(Path(out).read_text())

    for mode, r in results.items():
        t = r["timing"] or {}
        print(
            f"[{mode:>3}] wall {r['wall_s']:8.1f} s | peak RSS {r['peak_rss_mb']:8.0f} MB | "
            f"pass1 {t.get('pass1_seconds', float('nan')):7.1f} s | "
            f"pass2 {t.get('pass2_seconds', float('nan')):7.1f} s | "
            f"candidates {r['n_candidates']} | promoted {r['n_promoted']} | "
            f"tippett_p {r['tippett_p']}"
        )
    if "off" in results and "on" in results:
        a, b = results["off"], results["on"]
        checks = {
            "contracts": _same(a["contracts"], b["contracts"]),
            "null array": _same(a["null"], b["null"]),
            "real max|z|": _same(a["real_abs_z"], b["real_abs_z"]),
            "tippett_p": _same(a["tippett_p"], b["tippett_p"]),
        }
        for k, ok in checks.items():
            print(f"  {k:<12} {'identical' if ok else 'DIFFERENT'}")
        print(f"  speed-up     {a['wall_s'] / b['wall_s']:.2f}x "
              f"({a['wall_s'] - b['wall_s']:.1f} s saved)")
        if not all(checks.values()):
            sys.exit(1)


if __name__ == "__main__":
    main()
