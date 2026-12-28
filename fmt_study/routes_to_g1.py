#!/usr/bin/env python
"""Format study, Stage 4b: the shared routes as G1 episodes inside the replica.

Habitat (y-up, heading 0 looks along -z) -> MuJoCo replica (z-up, MP3D x, y):
    position: mj = (x, -z)          yaw: forward (-sin h, -cos h) in x-z
                                          -> (-sin h, cos h) in mj x-y
                                          -> yaw_mj = atan2(cos h, -sin h)
Writes the episode manifest stage2/record_clips.py reads.

    envs/vln-base/bin/python fmt_study/routes_to_g1.py --seed 0
"""
import argparse, json, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def main(argv=None):
    p = argparse.ArgumentParser(); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--routes", default="data/fmt_study/routes/routes.json")
    p.add_argument("--replica", default="data/fmt_study/replica/zsNo4HB9uLZ")
    p.add_argument("--out", default="data/fmt_study/routes/g1_manifest.jsonl")
    a = p.parse_args(argv)
    routes = json.loads((ROOT / a.routes).read_text())
    with open(ROOT / a.out, "w") as fh:
        for r in routes:
            wp = [[w[0], -w[2]] for w in r["waypoints"]]
            yaw = math.atan2(math.cos(r["start_yaw"]), -math.sin(r["start_yaw"]))
            ep = {"episode_id": r["id"], "layout_id": Path(a.replica).name + "_replica", "layout_dir": a.replica,
                  "split": "train", "start": {"position_xy": wp[0], "yaw_rad": yaw, "room": r["start_room"]},
                  "goal": {"position_xy": wp[-1], "success_radius_m": 1.0, "target_kind": "room",
                           "target_name": r["goal_room"], "target_room": r["goal_room"]},
                  "reference_path": {"waypoints_xy": wp, "optimal_length_m": r["geodesic_m"],
                                     "geodesic_length_m": r["geodesic_m"], "planner": "habitat_navmesh"},
                  "instruction": (r["instructions"] or [""])[0], "instructions": r["instructions"]}
            fh.write(json.dumps(ep) + "\n")
    print(f"{len(routes)} episodes -> {a.out}")

if __name__ == "__main__":
    main()
