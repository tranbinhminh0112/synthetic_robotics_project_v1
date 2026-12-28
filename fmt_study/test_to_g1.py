#!/usr/bin/env python
"""Format study, G1 benchmark step A0: the frozen Habitat test set as G1 episodes.

The 300 R2R episodes of the study house (fmt_study/eval/episodes.json.gz) are
turned into a manifest for the Stage 1 benchmark runner, inside the MuJoCo
replica of the same house. Start, start heading, goal and instruction are kept.

The reference path is NOT R2R's: R2R paths were planned for Habitat's 0.1 m
agent and hug walls and furniture edges, where the G1 (and its pure-pursuit
corner cutting) gets stuck -- the reason make_routes.py already plans training
routes on a navmesh recomputed for a 0.40 m footprint. Each test episode is
re-planned the same way: start and goal snapped onto that navmesh, shortest
path between them. Episodes that cannot be planned, or whose start or goal had
to move more than `--max-snap-m`, are written to a separate file and left out,
so every episode in the manifest is one the G1 could in principle walk.

Frames: Habitat (y-up, heading 0 = -z) -> replica (x, -z); heading h -> yaw
atan2(cos h, -sin h), as fmt_study/routes_to_g1.py.

    stage1/envs/streamvln-blackwell/bin/python fmt_study/test_to_g1.py \
        --out data/fmt_study/g1_eval/manifest_test300.jsonl --seed 0
"""
from __future__ import annotations

import argparse, gzip, json, math, sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from g1_vln.common.provenance import RunContext  # noqa: E402


def to_mj(p):
    return [float(p[0]), float(-p[2])]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=Path, default=ROOT / "fmt_study/eval/episodes.json.gz")
    p.add_argument("--routes-config", type=Path, default=ROOT / "configs/fmt_study/routes.yaml",
                   help="scene, scene_root and agent height")
    p.add_argument("--replica", default="data/fmt_study/replica/zsNo4HB9uLZ")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--agent-radius-m", type=float, default=0.25,
                   help="navmesh footprint for re-planning. 0.40 (training routes) keeps only 105/300 test "
                        "episodes (doorways close); 0.30 keeps 255; 0.25 keeps all 300, paths 0.22 m longer "
                        "than R2R on average (probe 2026-10-10). Whether the G1 gets through is what the "
                        "oracle run measures.")
    p.add_argument("--max-snap-m", type=float, default=0.5)
    p.add_argument("--success-radius-m", type=float, default=3.0, help="written into each episode (VLN-CE uses 3 m)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results-root", type=Path, default=ROOT / "results")
    a = p.parse_args(argv)
    import habitat_sim

    cfg = yaml.safe_load(a.routes_config.read_text())
    scene = cfg["scene"]
    glb = ROOT / cfg["scene_root"] / "mp3d" / scene / f"{scene}.glb"
    sc = habitat_sim.SimulatorConfiguration(); sc.scene_id = str(glb); sc.gpu_device_id = 0
    ag = habitat_sim.agent.AgentConfiguration(); ag.sensor_specifications = []
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sc, [ag])); sim.seed(a.seed)
    pf = sim.pathfinder
    nm = habitat_sim.NavMeshSettings(); nm.set_defaults()
    nm.agent_radius = a.agent_radius_m; nm.agent_height = float(cfg["route_agent_height_m"])
    assert sim.recompute_navmesh(pf, nm, include_static_objects=False), "navmesh recompute failed"

    eps = json.load(gzip.open(a.episodes))["episodes"]
    eps = [e for e in eps if e["scene_id"].split("/")[-2] == scene]
    ctx = RunContext.open(results_root=a.results_root, subdir="fmt_study/test_to_g1", seed=a.seed,
                          config=vars(a) | {"routes_config": cfg}, config_path=a.routes_config, root=ROOT,
                          extra={"episodes": len(eps)})
    kept, dropped = [], []
    for e in eps:
        rid = f"{scene}_{e['episode_id']}"
        s0, g0 = np.array(e["start_position"]), np.array(e["goals"][0]["position"])
        s, g = np.array(pf.snap_point(s0)), np.array(pf.snap_point(g0))
        snap_s = float(np.linalg.norm((s - s0)[[0, 2]])) if np.all(np.isfinite(s)) else math.inf
        snap_g = float(np.linalg.norm((g - g0)[[0, 2]])) if np.all(np.isfinite(g)) else math.inf
        path = habitat_sim.ShortestPath(); path.requested_start = s; path.requested_end = g
        ok = np.all(np.isfinite(s)) and np.all(np.isfinite(g)) and pf.find_path(path)
        why = None
        if not ok:
            why = "no_path"
        elif max(snap_s, snap_g) > a.max_snap_m:
            why = f"snap>{a.max_snap_m}m"
        if why:
            dropped.append({"episode_id": rid, "reason": why, "snap_start_m": round(snap_s, 3), "snap_goal_m": round(snap_g, 3)})
            continue
        q = e["start_rotation"]                               # [x, y, z, w]
        h = 2.0 * math.atan2(q[1], q[3])
        wp = [to_mj(w) for w in path.points]
        kept.append({
            "episode_id": rid, "layout_id": f"{scene}_replica", "layout_dir": a.replica, "split": "test",
            "trajectory_id": e["trajectory_id"],
            "start": {"position_xy": to_mj(e["start_position"]), "yaw_rad": math.atan2(math.cos(h), -math.sin(h))},
            "goal": {"position_xy": to_mj(e["goals"][0]["position"]), "success_radius_m": a.success_radius_m,
                     "target_kind": "point"},
            "reference_path": {"waypoints_xy": wp, "optimal_length_m": round(float(path.geodesic_distance), 3),
                               "geodesic_length_m": round(float(path.geodesic_distance), 3),
                               "planner": f"habitat_navmesh_r{nm.agent_radius:.2f}",
                               "r2r_geodesic_m": round(float(e["info"]["geodesic_distance"]), 3),
                               "snap_start_m": round(snap_s, 3), "snap_goal_m": round(snap_g, 3)},
            "instruction": e["instruction"]["instruction_text"].strip(),
            "instructions": [e["instruction"]["instruction_text"].strip()]})
    sim.close()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(k) + "\n" for k in kept))
    a.out.with_name(a.out.stem + "_dropped.json").write_text(json.dumps(dropped, indent=1))
    longer = [k["reference_path"]["geodesic_length_m"] - k["reference_path"]["r2r_geodesic_m"] for k in kept]
    rep = {"episodes": len(eps), "kept": len(kept), "dropped": len(dropped),
           "dropped_reasons": {r: sum(d["reason"] == r for d in dropped) for r in {d["reason"] for d in dropped}},
           "replanned_minus_r2r_m": {"mean": round(float(np.mean(longer)), 3), "max": round(float(np.max(longer)), 3)} if kept else None}
    ctx.write_json("test_to_g1_report.json", rep)
    print(json.dumps(rep, indent=1))
    print(f"-> {a.out}\n{ctx.revision_line()}")


if __name__ == "__main__":
    main()
