#!/usr/bin/env python
"""Step 1.8: summarise per-episode results into one Markdown table.

Ten episodes is a small sample, so every mean carries a bootstrap confidence
interval. With n = 10 those intervals are wide, and that is the honest picture:
a difference smaller than the interval is not a difference.

    envs/vln-base/bin/python benchmark/aggregate.py --models oracle internvla streamvln ticvla
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from g1_vln.common.provenance import RunContext, repo_root  # noqa: E402


def bootstrap_ci(values: Sequence[float], iterations: int, confidence: float,
                 rng: np.random.Generator) -> Optional[tuple]:
    """Percentile bootstrap of the mean. None when there is nothing to resample."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return None
    if v.size == 1:
        return (float(v[0]), float(v[0]))
    idx = rng.integers(0, v.size, size=(iterations, v.size))
    means = v[idx].mean(axis=1)
    lo = (1.0 - confidence) / 2.0
    return (float(np.quantile(means, lo)), float(np.quantile(means, 1.0 - lo)))


def fmt(mean: Optional[float], ci: Optional[tuple], unit: str = "",
        pct: bool = False, digits: int = 2) -> str:
    if mean is None or not np.isfinite(mean):
        return "-"
    scale = 100.0 if pct else 1.0
    s = f"{mean * scale:.{0 if pct else digits}f}{'%' if pct else unit}"
    if ci is None:
        return s
    return (f"{s} <sub>[{ci[0] * scale:.{0 if pct else digits}f}, "
            f"{ci[1] * scale:.{0 if pct else digits}f}]</sub>")


def load_model(results_dir: Path, model: str) -> List[Dict[str, Any]]:
    d = results_dir / model
    if not d.is_dir():
        return []
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(d.glob("*.json"))]


def summarise(rows: List[Dict[str, Any]], iterations: int, confidence: float,
              rng: np.random.Generator) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"episodes": 0}
    success = [float(bool(r["success"])) for r in rows]
    spl = [float(r["spl"]) for r in rows]
    ne = [float(r["navigation_error_m"]) for r in rows]
    col = [float(r["collision_events"]) for r in rows]
    fell = [float(bool(r["fell"])) for r in rows]
    steps = [float(r["steps"]) for r in rows]
    lat = [r["latency"].get("latency_mean_s") for r in rows]
    lat = [float(x) for x in lat if x is not None]

    def pack(name, values, **kw):
        return {"mean": float(np.mean(values)) if values else None,
                "ci": bootstrap_ci(values, iterations, confidence, rng), **kw}

    out = {
        "episodes": n,
        "successes": int(sum(success)),
        "sr": pack("sr", success),
        "spl": pack("spl", spl),
        "ne": pack("ne", ne),
        "collisions": pack("collisions", col),
        "fall_rate": pack("fall_rate", fell),
        "steps": pack("steps", steps),
        "latency": pack("latency", lat) if lat else {"mean": None, "ci": None},
        "terminations": {},
    }
    for r in rows:
        out["terminations"][r["termination"]] = out["terminations"].get(
            r["termination"], 0) + 1
    return out


def parse_args(argv=None) -> argparse.Namespace:
    root = repo_root()
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=root / "configs" / "benchmark.yaml")
    p.add_argument("--models", nargs="+",
                   default=["oracle", "internvla", "streamvln", "ticvla"])
    p.add_argument("--results-root", type=Path, default=root / "results")
    p.add_argument("--out", type=Path, default=root / "results" / "summary.md")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repo-root", type=Path, default=root)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    root = Path(args.repo_root)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    results_dir = args.results_root / cfg["benchmark_subdir"]
    rng = np.random.default_rng(args.seed)
    iterations = int(cfg["bootstrap"]["iterations"])
    confidence = float(cfg["bootstrap"]["confidence"])

    summaries, all_rows = {}, {}
    for model in args.models:
        rows = load_model(results_dir, model)
        all_rows[model] = rows
        summaries[model] = summarise(rows, iterations, confidence, rng)

    pct = int(confidence * 100)
    _man = [json.loads(l) for l in (root / "episodes" / "manifest_test.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    n_layouts = len({e["layout_id"] for e in _man})
    n_eps = len(_man)
    lines = [
        "# Stage 1 benchmark — Unitree G1 office navigation", "",
        f"Episodes: frozen test manifest, {summaries.get(args.models[0], {}).get('episodes', 0)} "
        f"episodes over {n_layouts} held-out layouts.",
        f"Locomotion policy: `{cfg.get('locomotion_checkpoint')}` — the same "
        "checkpoint for every row.",
        f"Brackets are {pct}% bootstrap confidence intervals of the mean "
        f"({iterations} resamples). With n = {n_eps} they are wide on purpose: a gap "
        "smaller than the interval is not a result.", "",
        "`oracle` is not a model. It is given the A* route and follows it with the "
        "same controller, so it bounds what the locomotion layer can do and any "
        "shortfall below it is navigation, not walking.", "",
        "| policy | SR | SPL | NE (m) | collisions/ep | fall rate | steps | "
        "inference (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for model in args.models:
        s = summaries[model]
        if not s.get("episodes"):
            lines.append(f"| **{model}** | – | – | – | – | – | – | – |")
            continue
        lines.append(
            f"| **{model}** | {fmt(s['sr']['mean'], s['sr']['ci'], pct=True)} "
            f"| {fmt(s['spl']['mean'], s['spl']['ci'], digits=3)} "
            f"| {fmt(s['ne']['mean'], s['ne']['ci'])} "
            f"| {fmt(s['collisions']['mean'], s['collisions']['ci'], digits=1)} "
            f"| {fmt(s['fall_rate']['mean'], s['fall_rate']['ci'], pct=True)} "
            f"| {fmt(s['steps']['mean'], s['steps']['ci'], digits=0)} "
            f"| {fmt(s['latency']['mean'], s['latency']['ci'], digits=3)} |")

    lines += ["", "## How an episode ends", "",
              "| policy | " + " | ".join(
                  sorted({k for s in summaries.values()
                          for k in s.get("terminations", {})})) + " |"]
    keys = sorted({k for s in summaries.values() for k in s.get("terminations", {})})
    lines.append("|---" * (len(keys) + 1) + "|")
    for model in args.models:
        s = summaries[model]
        lines.append(f"| {model} | " + " | ".join(
            str(s.get("terminations", {}).get(k, 0)) for k in keys) + " |")

    lines += ["", "## Metric definitions", "",
              f"- **SR** — the policy signalled STOP within "
              f"{cfg['metrics']['success_radius_m']} m of the goal. Ending a run "
              "on top of the goal without stopping is not a success: the "
              "instruction was not completed.",
              "- **SPL** — `optimal / max(actual, optimal)` on success, 0 on "
              "failure, averaged. `optimal` is the geodesic: the any-angle "
              "shortest path on a grid inflated by the collision clearance "
              "(manifest `geodesic_length_m`). With a 2 m success radius a "
              "policy can stop short of the goal and still succeed, so SPL "
              "saturates at 1 and tracks SR closely here.",
              "- **NE** — distance from the final position to the goal, over all "
              "episodes including failures.",
              f"- **collisions** — a PROXY: the robot's root came within "
              f"{cfg['metrics']['collision_clearance_m']} m of a wall or a piece "
              "of furniture. Entries into contact are counted, not steps spent "
              "there. True contact counting is confounded by the feet, which "
              "touch the floor every step.",
              "- **fall rate** — fraction of episodes ending in mjlab's "
              "`fell_over` termination (base tilt past 70°).",
              "- **inference** — mean wall-clock seconds per model call, not per "
              "control step. The models are called at different cadences "
              "(see docs/*_io.md), so this is cost per decision.", "",
              "## Per-episode", "",
              "| policy | episode | end | success | SPL | NE (m) | collisions | steps |",
              "|---|---|---|---|---|---|---|---|"]
    for model in args.models:
        for r in all_rows.get(model, []):
            lines.append(
                f"| {model} | {r['episode_id']} | {r['termination']} | "
                f"{'yes' if r['success'] else 'no'} | {r['spl']:.3f} | "
                f"{r['navigation_error_m']:.2f} | {r['collision_events']} | "
                f"{r['steps']} |")

    ctx = RunContext.open(results_root=args.results_root,
                          subdir=f"{cfg['benchmark_subdir']}/_aggregate",
                          seed=args.seed, config=cfg, config_path=args.config,
                          root=root, extra={"models": args.models})
    lines.insert(1, "")
    lines.insert(1, ctx.revision_line())
    text = "\n".join(lines) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    ctx.write_json("summary.json", summaries)
    ctx.write_text("summary.md", text)

    print(text)
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
