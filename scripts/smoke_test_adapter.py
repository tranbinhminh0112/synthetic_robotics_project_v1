#!/usr/bin/env python
"""Step 1.7 gate: drive the G1 with each VLN model for a few episodes.

The point is not success -- the models may well walk to the wrong place. The
point is that the chain holds: model output becomes a twist, the robot moves
sensibly, nothing crashes, and the per-step inference cost is measured.

    envs/mjlab/bin/python scripts/smoke_test_adapter.py --models internvla streamvln ticvla
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "src"))

from g1_vln.common.provenance import RunContext, git_revision, repo_root  # noqa: E402

from adapters.client import PolicyServerProcess, RemoteAdapter  # noqa: E402
from adapters.oracle import OracleAdapter  # noqa: E402
from benchmark.runner import EpisodeRunner  # noqa: E402


def load_episodes(manifest: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in
            manifest.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_args(argv=None) -> argparse.Namespace:
    root = repo_root()
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=root / "configs" / "adapters.yaml")
    p.add_argument("--runner-config", type=Path,
                   default=root / "configs" / "benchmark.yaml")
    p.add_argument("--manifest", type=Path,
                   default=root / "episodes" / "manifest_test.jsonl")
    p.add_argument("--models", nargs="+",
                   default=["oracle", "internvla", "streamvln", "ticvla"])
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results-root", type=Path, default=root / "results")
    p.add_argument("--repo-root", type=Path, default=root)
    p.add_argument("--no-video", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    root = Path(args.repo_root)
    acfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rcfg = yaml.safe_load(args.runner_config.read_text(encoding="utf-8"))
    rcfg["camera"] = acfg["camera"]
    episodes = load_episodes(args.manifest)[: args.episodes]
    if not episodes:
        raise SystemExit(f"no episodes in {args.manifest}")

    ctx = RunContext.open(results_root=args.results_root, subdir=rcfg["smoke_subdir"],
                          seed=args.seed, config={"adapters": acfg, "runner": rcfg},
                          config_path=args.config, root=root,
                          extra={"models": args.models,
                                 "manifest": str(args.manifest),
                                 "episodes": [e["episode_id"] for e in episodes]})

    rows: List[Dict[str, Any]] = []
    for model in args.models:
        print(f"\n{'=' * 70}\n{model}\n{'=' * 70}", flush=True)
        server = None
        try:
            if model == "oracle":
                adapter = OracleAdapter(acfg)
            else:
                log = ctx.path(f"server_{model}.log")
                t0 = time.perf_counter()
                server = PolicyServerProcess(model, acfg, seed=args.seed, log_path=log)
                health = server.wait_ready()
                print(f"  server up in {time.perf_counter() - t0:.1f}s: {health}",
                      flush=True)
                adapter = RemoteAdapter(model, acfg)
                adapter.cfg["seed"] = args.seed

            runner = None
            current_layout = None
            for ep in episodes:
                layout_dir = root / ep["layout_dir"]
                if layout_dir != current_layout:
                    if runner is not None:
                        runner.close()
                    runner = EpisodeRunner(rcfg, layout_dir, seed=args.seed,
                                           want_video=not args.no_video)
                    current_layout = layout_dir
                if model == "oracle":
                    adapter.set_route(ep["reference_path"]["waypoints_xy"],
                                      ep["goal"]["position_xy"])
                video = (ctx.path("videos") / f"{model}_{ep['episode_id']}.mp4"
                         if not args.no_video else None)
                res = runner.run(
                    ep, adapter,
                    max_steps=int(rcfg["episode"]["max_steps"]),
                    stuck_window=int(rcfg["episode"]["stuck_window"]),
                    stuck_min_progress_m=float(rcfg["episode"]["stuck_min_progress_m"]),
                    stuck_min_rotation_rad=float(
                        rcfg["episode"].get("stuck_min_rotation_rad", 0.0)),
                    collision_clearance_m=float(rcfg["metrics"]["collision_clearance_m"]),
                    success_radius_m=float(rcfg["metrics"]["success_radius_m"]),
                    video_path=video, video_every=int(rcfg["video"]["every"]),
                    third_person=rcfg["video"].get("camera"))
                d = res.__dict__.copy()
                d.pop("trajectory_xy")
                rows.append(d)
                print(f"  {ep['episode_id']:<20} {res.termination:<10} "
                      f"NE {res.navigation_error_m:5.2f} m  path {res.path_length_m:5.2f} m "
                      f"col {res.collision_events}  "
                      f"lat {res.latency.get('latency_mean_s') or 0:.3f}s  "
                      f"{'SUCCESS' if res.success else ''}{' ERROR: ' + res.error if res.error else ''}",
                      flush=True)
                ctx.write_json(f"episode_{model}_{ep['episode_id']}.json",
                               res.__dict__)
            if runner is not None:
                runner.close()
        finally:
            if server is not None:
                server.close()

    checks = {
        "all_models_ran": len({r["model"] for r in rows}) == len(args.models),
        "no_adapter_errors": all(r["error"] is None for r in rows),
        "robot_moved": all(r["path_length_m"] > 0.5 for r in rows),
        "videos_written": all(r["video"] for r in rows) if not args.no_video else True,
        "latency_recorded": all(
            (r["latency"].get("model_calls") or 0) > 0 or r["model"] == "oracle"
            for r in rows),
    }
    checks = {k: bool(v) for k, v in checks.items()}
    passed = all(checks.values())

    ctx.write_json("smoke_report.json",
                   {"gate_passed": passed, "checks": checks, "episodes": rows})
    lines = ["# Step 1.7 — adapter smoke test", "", ctx.revision_line(),
             f"run: `{ctx.run_dir.name}`  seed: {args.seed}", "",
             "| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lat = r["latency"].get("latency_mean_s")
        lines.append(
            f"| {r['model']} | {r['episode_id']} | {r['termination']} | "
            f"{r['navigation_error_m']:.2f} m | {r['path_length_m']:.2f} m | "
            f"{r['collision_events']} | {r['max_tilt_deg']:.1f}° | "
            f"{'-' if lat is None else f'{lat:.3f} s'} | "
            f"{r['latency'].get('arc_turns', 0)} |")
    lines += ["", "| check | result |", "|---|---|"]
    for k, v in checks.items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
    ctx.write_text("report.md", "\n".join(lines) + "\n")

    print()
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"\nGATE: {'PASSED' if passed else 'FAILED'}")
    print(f"results: {ctx.run_dir}")
    print(ctx.revision_line())
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
