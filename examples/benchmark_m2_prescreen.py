"""Benchmark of the experimental M2 pre-screen (issue #312).

Runs ``forge()`` (M0 → M2 + fast rotation null; Rule Discovery and the
registry skipped) once without the pre-screen and once per threshold in
``--taus``, each in a fresh process with the same ``PYTHONHASHSEED``, and
reports for each run:

* wall-clock time, M2 pass-1 / composition / pass-2 seconds, peak RSS;
* candidates discarded by the screen (final pass) and pass-2 pool size;
* recall against the run without screen: how many of its promoted contracts
  (and of its A/B-graded ones), matched by event id, are still promoted.

Usage
-----
    python examples/benchmark_m2_prescreen.py                      # ADA 1D fixture
    python examples/benchmark_m2_prescreen.py --data kpi_1h.parquet --timeframe 1H \\
        --taus 0.5,1.0,1.5 --override tpm_mode='"ranged"'
"""
from __future__ import annotations

import argparse
import ast
import json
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

    path = Path(args.data)
    kpi = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    overrides = {k: ast.literal_eval(v) for k, v in (o.split("=", 1) for o in args.override)}
    if args.tau != "off":
        overrides["prescreen_min_t"] = float(args.tau)
    ed_cfg, a_cfg, _ = forge_preset(args.preset, args.timeframe, asset=args.asset, **overrides)

    t0 = time.perf_counter()
    r = forge(
        kpi, asset=args.asset, timeframe=args.timeframe,
        event_discovery_config=ed_cfg, alpha_config=a_cfg,
        run_rule_discovery=False, run_registry=False, progress=args.progress,
    )
    wall = time.perf_counter() - t0
    out = {
        "tau": args.tau,
        "wall_s": wall,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "timing": r.composition_timing,
        "pool": len(r.candidates),
        "prescreened": getattr(r.alpha_discovery, "n_prescreened", 0),
        "promoted": sorted(c.event_candidate_id for c in r.promoted),
        "ab": sorted(c.event_candidate_id for c in r.contracts
                     if c.alpha_score is not None and c.alpha_score.grade in ("A", "B")),
    }
    Path(args.out).write_text(json.dumps(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(_FIXTURE))
    ap.add_argument("--timeframe", default="1D")
    ap.add_argument("--preset", default="balanced")
    ap.add_argument("--asset", default="ASSET")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--taus", default="0.5,1.0,1.5")
    ap.add_argument("--hash-seed", default="0")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--tau", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.tau:
        _child(args)
        return

    runs = ["off"] + [t.strip() for t in args.taus.split(",") if t.strip()]
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for tau in runs:
            out = os.path.join(tmp, f"{tau}.json")
            cmd = [sys.executable, __file__, "--tau", tau, "--out", out,
                   "--data", args.data, "--timeframe", args.timeframe,
                   "--preset", args.preset, "--asset", args.asset]
            for o in args.override:
                cmd += ["--override", o]
            if args.progress:
                cmd.append("--progress")
            subprocess.run(cmd, check=True, env=dict(os.environ, PYTHONHASHSEED=args.hash_seed))
            results.append(json.loads(Path(out).read_text()))

    base = results[0]
    bp, bab = set(base["promoted"]), set(base["ab"])
    print(f"{'tau':>5} | {'wall s':>7} | {'pass1':>6} | {'comp':>6} | {'pass2':>6} | "
          f"{'RSS MB':>7} | {'pool p2':>7} | {'screened':>8} | {'promoted kept':>14} | {'A/B kept':>10}")
    for r in results:
        t = r["timing"] or {}
        kp = len(bp & set(r["promoted"]))
        ka = len(bab & set(r["ab"]))
        print(f"{r['tau']:>5} | {r['wall_s']:7.1f} | {t.get('pass1_seconds', float('nan')):6.1f} | "
              f"{t.get('composition_seconds', float('nan')):6.1f} | {t.get('pass2_seconds', float('nan')):6.1f} | "
              f"{r['peak_rss_mb']:7.0f} | {r['pool']:7d} | {r['prescreened']:8d} | "
              f"{kp:5d}/{len(bp):<5d} +{len(set(r['promoted']) - bp):<3d} | {ka:4d}/{len(bab):<4d}")


if __name__ == "__main__":
    main()
