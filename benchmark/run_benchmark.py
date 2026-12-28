#!/usr/bin/env python
"""Step 1.8: run one policy over the frozen test manifest.

Refuses to start if the test manifest no longer matches its recorded digest,
because a number measured against a changed test set is not comparable with
anything.

    envs/mjlab/bin/python benchmark/run_benchmark.py --model streamvln --seed 0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "src"))

from g1_vln.common.provenance import RunContext, repo_root  # noqa: E402

from adapters.client import PolicyServerProcess, RemoteAdapter  # noqa: E402
from adapters.oracle import OracleAdapter  # noqa: E402
from benchmark.runner import EpisodeRunner  # noqa: E402

MODELS = ("oracle", "internvla", "streamvln", "ticvla")


def verify_manifest(manifest: Path, config: Path, python: Path) -> Dict[str, Any]:
    """Run scripts/verify_manifest.py and fail loudly if the test set moved."""
    out = subprocess.run(
        [str(python), str(_REPO / "scripts" / "verify_manifest.py"),
         "--config", str(config), "--manifest", str(manifest), "--json"],
        capture_output=True, text=True, cwd=str(_REPO))
    try:
        result = json.loads(out.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"verify_manifest.py produced no JSON:\n{out.stdout}\n{out.stderr}")
    if not result.get("ok"):
        raise SystemExit(
            "Refusing to benchmark against a changed test set:\n  "
            + "\n  ".join(result.get("problems", [])))
    return result


def parse_args(argv=None) -> argparse.Namespace:
    root = repo_root()
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--manifest", type=Path,
                   default=root / "episodes" / "manifest_test.jsonl")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", type=Path, default=root / "configs" / "benchmark.yaml")
    p.add_argument("--adapters-config", type=Path,
                   default=root / "configs" / "adapters.yaml")
    p.add_argument("--episodes-config", type=Path,
                   default=root / "configs" / "episodes.yaml")
    p.add_argument("--results-root", type=Path, default=root / "results")
    p.add_argument("--repo-root", type=Path, default=root)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="only the first N episodes")
    p.add_argument("--shard", type=int, default=0,
                   help="this worker's index, 0-based")
    p.add_argument("--num-shards", type=int, default=1,
                   help="split the manifest across this many workers. Each one "
                        "loads its own copy of the model, so the GPU runs "
                        "several episodes at once instead of one. A single "
                        "episode is inference-bound, so this is where the "
                        "speed is; see NOTES P-1.8-b.")
    p.add_argument("--port-offset", type=int, default=0,
                   help="added to the model's configured port so shards do not "
                        "collide")
    p.add_argument("--skip-done", action="store_true",
                   help="skip episodes that already have a result JSON whose "
                        "termination is not 'error' (resume after a crash)")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--skip-verify", action="store_true",
                   help="only for debugging; never for a reported number")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    root = Path(args.repo_root)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    acfg = yaml.safe_load(args.adapters_config.read_text(encoding="utf-8"))
    cfg["camera"] = acfg["camera"]

    verification = None
    if not args.skip_verify:
        verification = verify_manifest(args.manifest, args.episodes_config,
                                       root / "envs" / "vln-base" / "bin" / "python")
        print(f"test set verified: {verification['episodes']} episodes, "
              f"sha256 {verification['sha256_actual'][:16]}...")

    episodes: List[Dict[str, Any]] = [
        json.loads(line) for line in
        args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        episodes = episodes[: args.limit]
    if args.num_shards > 1:
        # Round-robin rather than contiguous blocks: episodes differ in length,
        # and contiguous blocks would leave one worker with all the long ones.
        episodes = episodes[args.shard::args.num_shards]
        if not episodes:
            print(f"shard {args.shard}/{args.num_shards}: nothing to do")
            return 0
        print(f"shard {args.shard}/{args.num_shards}: "
              + ", ".join(e["episode_id"] for e in episodes))
    if args.port_offset and args.model != "oracle":  # the oracle has no server
        acfg["models"][args.model]["port"] = (
            int(acfg["models"][args.model]["port"]) + args.port_offset)
    max_steps = args.max_steps or int(cfg["episode"]["max_steps"])

    out_dir = args.results_root / cfg["benchmark_subdir"] / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_done:
        def _done(ep):
            f = out_dir / f"{ep['episode_id']}.json"
            return (f.is_file() and json.loads(f.read_text(encoding="utf-8"))
                    .get("termination") != "error")
        before = len(episodes)
        episodes = [e for e in episodes if not _done(e)]
        print(f"--skip-done: {before - len(episodes)} already done, {len(episodes)} to run")
        if not episodes:
            return 0
    shard_tag = f"_shard{args.shard}" if args.num_shards > 1 else ""
    ctx = RunContext.open(results_root=args.results_root,
                          subdir=f"{cfg['benchmark_subdir']}/_runs", seed=args.seed,
                          config={"benchmark": cfg, "adapters": acfg},
                          config_path=args.config, root=root,
                          extra={"model": args.model,
                                 "manifest": str(args.manifest),
                                 "manifest_sha256": (verification or {}).get("sha256_actual"),
                                 "locomotion_checkpoint": cfg.get("locomotion_checkpoint"),
                                 "max_steps": max_steps,
                                 "shard": args.shard,
                                 "num_shards": args.num_shards,
                                 "episodes": [e["episode_id"] for e in episodes]})

    server = None
    t_start = time.time()
    try:
        if args.model == "oracle":
            adapter = OracleAdapter(acfg)
        else:
            server = PolicyServerProcess(
                args.model, acfg, seed=args.seed,
                log_path=ctx.path(f"server_{args.model}{shard_tag}.log"))
            health = server.wait_ready()
            print(f"server: {health}")
            adapter = RemoteAdapter(args.model, acfg)
            adapter.cfg["seed"] = args.seed

        runner = None
        current_layout = None
        rows: List[Dict[str, Any]] = []
        for ep in episodes:
            layout_dir = root / ep["layout_dir"]
            if layout_dir != current_layout:
                if runner is not None:
                    runner.close()
                runner = EpisodeRunner(cfg, layout_dir, seed=args.seed,
                                       want_video=not args.no_video)
                current_layout = layout_dir
            if args.model == "oracle":
                adapter.set_route(ep["reference_path"]["waypoints_xy"],
                                  ep["goal"]["position_xy"])
            video = (out_dir / "videos" / f"{ep['episode_id']}.mp4"
                     if not args.no_video else None)
            res = runner.run(
                ep, adapter, max_steps=max_steps,
                stuck_window=int(cfg["episode"]["stuck_window"]),
                stuck_min_progress_m=float(cfg["episode"]["stuck_min_progress_m"]),
                stuck_min_rotation_rad=float(
                    cfg["episode"].get("stuck_min_rotation_rad", 0.0)),
                collision_clearance_m=float(cfg["metrics"]["collision_clearance_m"]),
                success_radius_m=float(cfg["metrics"]["success_radius_m"]),
                video_path=video, video_every=int(cfg["video"]["every"]),
                third_person=cfg["video"].get("camera"))
            payload = res.__dict__.copy()
            payload["manifest_sha256"] = (verification or {}).get("sha256_actual")
            payload["locomotion_checkpoint"] = str(runner.checkpoint)
            (out_dir / f"{ep['episode_id']}.json").write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            rows.append({k: v for k, v in payload.items() if k != "trajectory_xy"})
            print(f"  {ep['episode_id']:<20} {res.termination:<10} "
                  f"SR {'1' if res.success else '0'}  SPL {res.spl:.3f}  "
                  f"NE {res.navigation_error_m:5.2f} m  col {res.collision_events}  "
                  f"steps {res.steps:4d}  "
                  f"lat {res.latency.get('latency_mean_s') or 0:.3f} s", flush=True)
        if runner is not None:
            runner.close()
    finally:
        if server is not None:
            server.close()

    wall = time.time() - t_start
    ctx.write_json(f"episodes{shard_tag}.json",
                   {"model": args.model, "shard": args.shard,
                    "num_shards": args.num_shards, "wall_s": wall,
                    "episodes": rows})
    n = len(rows)
    sr = sum(r["success"] for r in rows) / n if n else 0.0
    print(f"\n{args.model}: SR {sr * 100:.0f}%  ({sum(r['success'] for r in rows)}/{n}) "
          f"in {wall / 60:.1f} min")
    print(f"per-episode results: {out_dir}")
    print(ctx.revision_line())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
