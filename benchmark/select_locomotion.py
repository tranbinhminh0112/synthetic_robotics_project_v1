#!/usr/bin/env python
"""Pick the locomotion checkpoint, using the TRAIN split only.

The walking policy is shared by every model, so the benchmark measures the
models only if they all walk on the same legs. Which checkpoint those legs come
from is a choice, and choosing it on the test episodes would leak: the number
that follows would partly be the checkpoint fitted to the test set.

So the choice is made with the oracle -- which has the route and therefore
exercises nothing but locomotion and control -- on `manifest_train.jsonl`.

    envs/mjlab/bin/python benchmark/select_locomotion.py --every 2500
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "src"))

from g1_vln.common.provenance import RunContext, repo_root  # noqa: E402

from adapters.oracle import OracleAdapter  # noqa: E402
from benchmark.runner import EpisodeRunner  # noqa: E402


def candidates(log_root: Path, experiment: str, every: int, minimum: int) -> List[Path]:
    runs = sorted((log_root / experiment).glob("*/"))
    if not runs:
        raise FileNotFoundError(f"no runs under {log_root / experiment}")
    latest = max(runs)
    found: Dict[int, Path] = {}
    for p in latest.glob("model_*.pt"):
        m = re.match(r"model_(\d+)\.pt$", p.name)
        if m:
            found[int(m.group(1))] = p
    if not found:
        raise FileNotFoundError(f"no model_*.pt in {latest}")
    top = max(found)
    picked = [found[i] for i in sorted(found)
              if i >= minimum and (i % every == 0 or i == top)]
    if found[top] not in picked:
        picked.append(found[top])
    return picked


def parse_args(argv=None) -> argparse.Namespace:
    root = repo_root()
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=root / "configs" / "benchmark.yaml")
    p.add_argument("--adapters-config", type=Path,
                   default=root / "configs" / "adapters.yaml")
    p.add_argument("--manifest", type=Path,
                   default=root / "episodes" / "manifest_train.jsonl")
    p.add_argument("--every", type=int, default=2500)
    p.add_argument("--minimum", type=int, default=2500)
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results-root", type=Path, default=root / "results")
    p.add_argument("--repo-root", type=Path, default=root)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    root = Path(args.repo_root)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    acfg = yaml.safe_load(args.adapters_config.read_text(encoding="utf-8"))
    cfg["camera"] = acfg["camera"]
    cfg.pop("locomotion_checkpoint", None)  # this script is what decides it

    episodes = [json.loads(l) for l in
                args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Spread the sample over the train layouts rather than taking a prefix.
    by_layout: Dict[str, List[Dict[str, Any]]] = {}
    for e in episodes:
        by_layout.setdefault(e["layout_id"], []).append(e)
    chosen: List[Dict[str, Any]] = []
    i = 0
    while len(chosen) < args.episodes and any(len(v) > i for v in by_layout.values()):
        for layout in sorted(by_layout):
            if len(by_layout[layout]) > i and len(chosen) < args.episodes:
                chosen.append(by_layout[layout][i])
        i += 1

    log_root = root / cfg["log_root"]
    # The experiment directory comes from the task's own rl_cfg, not a literal:
    # the spin task writes to g1_velocity_spin, and hard-coding the stock name
    # silently sweeps the wrong policy's checkpoints.
    import mjlab.tasks  # noqa: F401
    from g1_vln.stage1_benchmark.spin_task import register as _reg
    _reg()
    from mjlab.tasks.registry import load_rl_cfg
    experiment = load_rl_cfg(cfg["task_id"]).experiment_name
    print(f"experiment: {experiment}")
    ckpts = candidates(log_root, experiment, args.every, args.minimum)
    print(f"{len(ckpts)} checkpoints x {len(chosen)} train episodes "
          f"({', '.join(e['episode_id'] for e in chosen)})\n")

    ctx = RunContext.open(results_root=args.results_root,
                          subdir="step1_8_locomotion_selection", seed=args.seed,
                          config=cfg, config_path=args.config, root=root,
                          extra={"manifest": str(args.manifest),
                                 "episodes": [e["episode_id"] for e in chosen],
                                 "candidates": [c.name for c in ckpts],
                                 "max_steps": args.max_steps})

    table: List[Dict[str, Any]] = []
    for ckpt in ckpts:
        iteration = int(re.match(r"model_(\d+)\.pt$", ckpt.name).group(1))
        runner = None
        current = None
        rows = []
        adapter = OracleAdapter(acfg)
        for ep in chosen:
            layout_dir = root / ep["layout_dir"]
            if layout_dir != current:
                if runner is not None:
                    runner.close()
                runner = EpisodeRunner(cfg, layout_dir, seed=args.seed,
                                       checkpoint=ckpt, want_video=False)
                current = layout_dir
            adapter.set_route(ep["reference_path"]["waypoints_xy"],
                              ep["goal"]["position_xy"])
            res = runner.run(ep, adapter, max_steps=args.max_steps,
                             stuck_window=int(cfg["episode"]["stuck_window"]),
                             stuck_min_progress_m=float(cfg["episode"]["stuck_min_progress_m"]),
                             collision_clearance_m=float(cfg["metrics"]["collision_clearance_m"]),
                             success_radius_m=float(cfg["metrics"]["success_radius_m"]),
                             video_path=None)
            rows.append(res.__dict__)
        if runner is not None:
            runner.close()

        sr = float(np.mean([r["success"] for r in rows]))
        spl = float(np.mean([r["spl"] for r in rows]))
        ne = float(np.mean([r["navigation_error_m"] for r in rows]))
        col = float(np.mean([r["collision_events"] for r in rows]))
        fell = float(np.mean([r["fell"] for r in rows]))
        table.append({"iteration": iteration, "checkpoint": str(ckpt), "sr": sr,
                      "spl": spl, "ne": ne, "collisions": col, "fall_rate": fell,
                      "episodes": [{"episode_id": r["episode_id"],
                                    "success": r["success"],
                                    "termination": r["termination"],
                                    "ne": r["navigation_error_m"]} for r in rows]})
        print(f"  iter {iteration:6d}  SR {sr * 100:5.1f}%  SPL {spl:.3f}  "
              f"NE {ne:5.2f} m  col {col:.1f}  fall {fell * 100:.0f}%", flush=True)

    # Highest success rate, then SPL, then FEWER COLLISIONS, then smaller error.
    # Collisions outrank the error on purpose: among checkpoints that all score
    # 100% the navigation errors differ by about 3 cm, which is noise, while the
    # collision counts differ fivefold, which is not.
    best = max(table, key=lambda r: (r["sr"], r["spl"], -r["collisions"], -r["ne"]))
    ctx.write_json("selection.json", {"table": table, "best": best})
    lines = ["# Locomotion checkpoint selection (train split only)", "",
             ctx.revision_line(),
             f"{len(chosen)} train episodes, max {args.max_steps} steps, oracle adapter.",
             "", "| iteration | SR | SPL | NE (m) | collisions | fall rate |",
             "|---|---|---|---|---|---|"]
    for r in table:
        mark = " **<- chosen**" if r["iteration"] == best["iteration"] else ""
        lines.append(f"| {r['iteration']}{mark} | {r['sr'] * 100:.0f}% | "
                     f"{r['spl']:.3f} | {r['ne']:.2f} | {r['collisions']:.1f} | "
                     f"{r['fall_rate'] * 100:.0f}% |")
    lines += ["", f"Chosen: `{best['checkpoint']}`", "",
              "Selected on the TRAIN layouts. The test manifest was not touched."]
    ctx.write_text("report.md", "\n".join(lines) + "\n")

    print(f"\nbest: iteration {best['iteration']}  SR {best['sr'] * 100:.0f}%  "
          f"SPL {best['spl']:.3f}")
    print(f"set in configs/benchmark.yaml:\n  locomotion_checkpoint: "
          f"\"{Path(best['checkpoint']).relative_to(root)}\"")
    print(f"results: {ctx.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
