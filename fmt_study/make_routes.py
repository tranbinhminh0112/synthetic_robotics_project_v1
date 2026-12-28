#!/usr/bin/env python
"""Format study, Stage 2a: sample training routes in one MP3D house.

One set of routes is shared by every data format (R1 scan render, R2 MuJoCo
replica, R3 replica + Cosmos), so the formats differ only in their pixels.

Routes are geodesic shortest paths on the house's navmesh (Habitat's own A*,
`pathfinder.find_path`). Constraints (configs/fmt_study/routes.yaml):
  * length within [min_m, max_m];
  * both ends at least `forbidden_clearance_m` from every start/goal of the
    frozen test trajectories (fmt_study/eval/forbidden_pairs.json);
  * starts and goals at least `separation_m` from every route already taken;
  * single floor: both ends within `same_floor_tol_m` in height.
With --reverse, every sampled path is also used backwards (`<id>b`): same
corridor, opposite views and its own instructions. For each route: waypoints, start yaw (facing the first leg), start/goal room
from the .house regions, and `keyframes` RGB images along the path (the views
Qwen gets in Stage 2b).

    stage1/envs/streamvln-blackwell/bin/python fmt_study/make_routes.py \
        --config configs/fmt_study/routes.yaml --n 3 --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from g1_vln.common.provenance import RunContext, repo_root  # noqa: E402

REGION_NAMES = {  # Matterport3D region label codes (README of the dataset)
    "a": "bathroom", "b": "bedroom", "c": "closet", "d": "dining room", "e": "entryway",
    "f": "family room", "g": "garage", "h": "hallway", "i": "library", "j": "laundry room",
    "k": "kitchen", "l": "living room", "m": "meeting room", "n": "lounge", "o": "office",
    "p": "porch", "r": "game room", "s": "stairs", "t": "toilet", "u": "utility room",
    "v": "tv room", "w": "gym", "x": "outdoor", "y": "balcony", "z": "other room",
    "B": "bar", "C": "classroom", "D": "dining booth", "S": "spa", "Z": None, "-": None}


def mp3d_to_habitat(p):
    """MP3D .house is z-up; Habitat is y-up with z = -y_mp."""
    return np.array([p[0], p[2], -p[1]], dtype=float)


def load_house(path: Path):
    regions, cats, objects = [], {}, []
    for line in path.read_text().splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "R":
            lo = mp3d_to_habitat([float(v) for v in f[9:12]])
            hi = mp3d_to_habitat([float(v) for v in f[12:15]])
            regions.append({"index": int(f[1]), "code": f[5], "name": REGION_NAMES.get(f[5]),
                            "min": np.minimum(lo, hi), "max": np.maximum(lo, hi)})
        elif f[0] == "C":
            cats[int(f[1])] = f[5] if len(f) > 5 else ""
        elif f[0] == "O":
            objects.append({"region": int(f[2]), "category": cats.get(int(f[3]), ""),
                            "center": mp3d_to_habitat([float(v) for v in f[4:7]]).tolist(),
                            "half_extent_mp3d": [float(v) for v in f[13:16]]})
    for o in objects:  # categories were defined after objects in some files
        if not o["category"] and o.get("cat_index") in cats:
            o["category"] = cats[o["cat_index"]]
    return regions, objects


def room_of(regions, p):
    best = None
    for r in regions:
        if np.all(p[[0, 2]] >= r["min"][[0, 2]] - 0.05) and np.all(p[[0, 2]] <= r["max"][[0, 2]] + 0.05):
            area = np.prod((r["max"] - r["min"])[[0, 2]])
            if best is None or area < best[0]:
                best = (area, r)
    return (best[1]["name"], best[1]["index"]) if best else (None, None)


def route_record(rid, pts, sroom, groom, geodesic, agent, sim, out, root, cfg, scene):
    """Route dict + keyframes rendered along it, each facing the direction of travel."""
    import habitat_sim
    from PIL import Image
    d = pts[1] - pts[0]
    yaw = math.atan2(-d[0], -d[2])  # Habitat: heading 0 looks down -z
    cum = np.concatenate([[0], np.cumsum([np.linalg.norm(b - c) for b, c in zip(pts[1:], pts[:-1])])])
    kf = []
    for k, t in enumerate(np.linspace(0, cum[-1] * 0.999, int(cfg["keyframes"]))):
        i = int(np.searchsorted(cum, t, side="right") - 1)
        seg = pts[i + 1] - pts[i]
        pos = pts[i] + seg * ((t - cum[i]) / max(np.linalg.norm(seg), 1e-6))
        st = agent.get_state(); st.position = pos.astype(np.float32)
        st.rotation = habitat_sim.utils.common.quat_from_angle_axis(math.atan2(-seg[0], -seg[2]), np.array([0.0, 1.0, 0.0]))
        agent.set_state(st)
        img = sim.get_sensor_observations()["rgb"][..., :3]
        fn = out / "keyframes" / f"{rid}_k{k}.jpg"; Image.fromarray(img).save(fn, quality=92)
        kf.append(str(fn.relative_to(root)))
    return {"id": rid, "scene": f"mp3d/{scene}/{scene}.glb",
            "waypoints": [q.tolist() for q in pts], "start_yaw": yaw,
            "geodesic_m": round(float(geodesic), 3),
            "start_room": sroom[0], "goal_room": groom[0],
            "goal_region_index": groom[1], "keyframes": kf, "instructions": []}


def main(argv=None) -> int:
    import habitat_sim
    from PIL import Image
    root = repo_root()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=root / "configs" / "fmt_study" / "routes.yaml")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--reverse", action="store_true",
                   help="also add every route walked backwards (id suffix 'b'); --n counts both")
    p.add_argument("--results-root", type=Path, default=root / "results")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    scene = cfg["scene"]
    out = (root / a.out).resolve() if a.out else root / cfg["out_dir"]
    (out / "keyframes").mkdir(parents=True, exist_ok=True)
    glb = root / cfg["scene_root"] / "mp3d" / scene / f"{scene}.glb"
    regions, objects = load_house(glb.with_suffix(".house"))
    forbidden = json.loads((root / cfg["forbidden_pairs"]).read_text())
    forb_pts = np.array([q[k] for q in forbidden for k in ("start", "goal")], dtype=float)

    sim_cfg = habitat_sim.SimulatorConfiguration(); sim_cfg.scene_id = str(glb); sim_cfg.gpu_device_id = 0
    cam = cfg["camera"]
    rgb = habitat_sim.CameraSensorSpec(); rgb.uuid = "rgb"; rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.resolution = [int(cam["height"]), int(cam["width"])]; rgb.position = [0.0, float(cam["height_m"]), 0.0]
    rgb.hfov = float(cam["hfov_deg"])
    ag = habitat_sim.agent.AgentConfiguration(); ag.sensor_specifications = [rgb]
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [ag]))
    sim.seed(a.seed)
    pf = sim.pathfinder
    # Routes must be walkable by the G1, not only by the VLN-CE point agent
    # (radius 0.1 m): on the stock navmesh the paths hug walls and door frames
    # and the G1 got stuck 0.12-0.20 m from a wall on 2 of 3 routes. Recompute
    # the navmesh for the G1's footprint; a route valid for it is valid for both.
    nm = habitat_sim.NavMeshSettings(); nm.set_defaults()
    nm.agent_radius = float(cfg["route_agent_radius_m"]); nm.agent_height = float(cfg["route_agent_height_m"])
    assert sim.recompute_navmesh(pf, nm, include_static_objects=False), "navmesh recompute failed"
    rng = np.random.default_rng(a.seed)
    agent = sim.initialize_agent(0)

    s = cfg["sampling"]
    routes, tried = [], 0
    ctx = RunContext.open(results_root=a.results_root, subdir=cfg["results_subdir"], seed=a.seed,
                          config=cfg, config_path=a.config, root=root, extra={"n": a.n, "out": str(out)})
    while len(routes) < a.n and tried < int(s["attempts"]):
        tried += 1
        p0, p1 = np.array(pf.get_random_navigable_point()), np.array(pf.get_random_navigable_point())
        if abs(p0[1] - p1[1]) > float(s["same_floor_tol_m"]):
            continue
        path = habitat_sim.ShortestPath(); path.requested_start = p0; path.requested_end = p1
        if not pf.find_path(path) or not (float(s["min_m"]) <= path.geodesic_distance <= float(s["max_m"])):
            continue
        ends = np.stack([p0, p1])
        if np.min(np.linalg.norm(forb_pts[None, :, [0, 2]] - ends[:, None, [0, 2]], axis=2)) < float(s["forbidden_clearance_m"]):
            continue
        if routes:
            prev = np.array([r["waypoints"][0] for r in routes] + [r["waypoints"][-1] for r in routes])
            if np.min(np.linalg.norm(prev[None, :, [0, 2]] - ends[:, None, [0, 2]], axis=2)) < float(s["separation_m"]):
                continue
        sroom, groom = room_of(regions, p0), room_of(regions, p1)
        if s.get("require_named_rooms", True) and (sroom[0] is None or groom[0] is None or sroom[0] == groom[0]):
            continue
        pts = [np.array(q) for q in path.points]
        k = len({r["id"].rstrip("b") for r in routes})
        legs = [(f"{scene}_r{k:03d}", pts, sroom, groom)]
        if a.reverse:  # the same corridor walked the other way: new views, new instruction
            legs.append((f"{scene}_r{k:03d}b", pts[::-1], groom, sroom))
        for rid, pts_, sroom_, groom_ in legs:
            routes.append(route_record(rid, pts_, sroom_, groom_, path.geodesic_distance, agent, sim, out, root, cfg, scene))
            print(f"  {rid}: {path.geodesic_distance:5.2f} m  {sroom_[0]} -> {groom_[0]}  ({len(pts_)} waypoints)", flush=True)
    sim.close()
    vocab = sorted({o["category"] for o in objects if o["category"]})
    rooms = sorted({r["name"] for r in regions if r["name"]})
    (out / "routes.json").write_text(json.dumps(routes, indent=1))
    (out / "scene_vocab.json").write_text(json.dumps({"rooms": rooms, "object_categories": vocab}, indent=1))
    ctx.write_json("routes_report.json", {"routes": len(routes), "attempts": tried})
    print(f"\n{len(routes)} routes in {tried} attempts -> {out/'routes.json'}\n{ctx.revision_line()}")
    return 0 if len(routes) >= a.n else 1


if __name__ == "__main__":
    raise SystemExit(main())
