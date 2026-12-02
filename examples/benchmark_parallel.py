"""Benchmark & equivalence check of ``forge(n_jobs=...)`` (process parallelism).

Runs the **full** pipeline (M0 → M4) once per ``n_jobs`` value, each in a
fresh process with the same ``PYTHONHASHSEED``, and reports wall-clock time,
per-stage timings, peak RSS (parent + workers) and whether contracts, the
search-level null, Rule Discovery verdicts / validated rules and the registry
are identical to the ``n_jobs=1`` run.

Usage
-----
    python examples/benchmark_parallel.py                           # ADA 1D fixture
    python examples/benchmark_parallel.py --data kpi_1h.parquet --timeframe 1H \\
        --jobs 1,2,4 --override tpm_mode='"ranged"'
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "ADA_1D_TRAIN.parquet"


def _digest(obj) -> str:
    return hashlib.sha256(repr(obj).encode()).hexdigest()[:16]


def _registry_view(reg):
    """Order-sensitive, comparable view of the registry's catalogue."""
    if reg is None:
        return None
    for name in ("summary", "to_frame", "catalogue"):
        f = getattr(reg, name, None)
        if callable(f):
            try:
                v = f()
                return v.to_csv() if hasattr(v, "to_csv") else repr(v)
            except Exception:
                continue
    return repr(sorted(vars(reg).keys()))


def _child(args: argparse.Namespace) -> None:
    import logging
    from dataclasses import asdict

    import pandas as pd

    from forgedge import forge
    from forgedge.presets import forge_preset

    stages = []

    class _H(logging.Handler):
        def emit(self, rec):
            stages.append((time.perf_counter(), rec.getMessage()))

    logging.getLogger("forgedge.forge").addHandler(_H())
    logging.getLogger("forgedge.forge").setLevel(logging.INFO)

    path = Path(args.data)
    kpi = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    overrides = {k: ast.literal_eval(v) for k, v in (o.split("=", 1) for o in args.override)}
    ed_cfg, a_cfg, rd_cfg = forge_preset(args.preset, args.timeframe, asset=args.asset, **overrides)

    t0 = time.perf_counter()
    r = forge(
        kpi, asset=args.asset, timeframe=args.timeframe,
        event_discovery_config=ed_cfg, alpha_config=a_cfg, rule_discovery_config=rd_cfg,
        progress=args.progress, n_jobs=args.n_jobs,
    )
    wall = time.perf_counter() - t0

    def stage_t(prefix):
        ts = [t for t, m in stages if m.split("] ", 1)[-1].startswith(prefix)]
        return ts[0] - t0 if ts else float("nan")

    cal = r.calibration
    rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    rss_children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    out = {
        "n_jobs": args.n_jobs,
        "wall_s": wall,
        "m2_start": stage_t("M2"),
        "m3_start": stage_t("M3 Rule Discovery — backtesting"),
        "m4_start": stage_t("M4 Rule Registry — cataloguing"),
        "rss_parent_mb": rss_self,
        "rss_max_worker_mb": rss_children,
        "n_contracts": len(r.contracts),
        "n_promoted": len(r.promoted),
        "n_edge": sum(1 for _, x in r.rule_responses if x.verdict == "EDGE"),
        "n_partial": sum(1 for _, x in r.rule_responses if x.verdict == "PARTIAL-EDGE"),
        "digest_contracts": _digest([asdict(c) for c in r.contracts]),
        "digest_null": _digest(cal.null_arrays if cal else None),
        "digest_verdicts": _digest([(c.alpha_id, x.verdict, x.rejection_reasons)
                                    for c, x in r.rule_responses]),
        "digest_rules": _digest([repr(x.validated_rule) for _, x in r.rule_responses]),
        "digest_registry": _digest(_registry_view(r.registry)),
    }
    Path(args.out).write_text(json.dumps(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(_FIXTURE))
    ap.add_argument("--timeframe", default="1D")
    ap.add_argument("--preset", default="balanced")
    ap.add_argument("--asset", default="ASSET")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--jobs", default="1,2,4")
    ap.add_argument("--hash-seed", default="0")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--n-jobs", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.out:
        _child(args)
        return

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for nj in [int(x) for x in args.jobs.split(",")]:
            out = os.path.join(tmp, f"{nj}.json")
            cmd = [sys.executable, __file__, "--n-jobs", str(nj), "--out", out,
                   "--data", args.data, "--timeframe", args.timeframe,
                   "--preset", args.preset, "--asset", args.asset]
            for o in args.override:
                cmd += ["--override", o]
            if args.progress:
                cmd.append("--progress")
            subprocess.run(cmd, check=True, env=dict(os.environ, PYTHONHASHSEED=args.hash_seed))
            results.append(json.loads(Path(out).read_text()))

    base = results[0]
    keys = [k for k in base if k.startswith("digest_")]
    print(f"{'n_jobs':>6} | {'wall s':>7} | {'M1 s':>6} | {'M2 s':>6} | {'M3 s':>6} | "
          f"{'M4 s':>6} | {'RSS parent':>10} | {'RSS worker':>10} | identical to first")
    for r in results:
        m1 = r["m2_start"]
        m2 = r["m3_start"] - r["m2_start"]
        m3 = r["m4_start"] - r["m3_start"]
        m4 = r["wall_s"] - r["m4_start"]
        same = all(r[k] == base[k] for k in keys)
        print(f"{r['n_jobs']:>6} | {r['wall_s']:7.1f} | {m1:6.1f} | {m2:6.1f} | {m3:6.1f} | "
              f"{m4:6.1f} | {r['rss_parent_mb']:7.0f} MB | {r['rss_max_worker_mb']:7.0f} MB | "
              f"{'yes' if same else 'NO ' + str([k for k in keys if r[k] != base[k]])}")
    print(f"promoted {base['n_promoted']}/{base['n_contracts']}, "
          f"EDGE {base['n_edge']}, PARTIAL-EDGE {base['n_partial']}")


if __name__ == "__main__":
    main()
