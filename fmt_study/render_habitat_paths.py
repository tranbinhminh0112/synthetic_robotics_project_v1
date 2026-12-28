#!/usr/bin/env python
"""Render navigation routes in Habitat as StreamVLN training trajectories.

Data-format study, Stage 0 (training smoke data) and Stage 3 (R1, "render from
the scan"). The agent is moved with VLN-CE's discrete actions (forward 0.25 m,
turn 15 deg) along a route, one RGB frame is saved BEFORE each action, and the
route is written in the layout StreamVLN's loader reads
(streamvln/dataset/vln_action_dataset.py:631-663 and the __getitem__ that lists
<video>/rgb/ sorted):

    <out>/images/<video_id>/rgb/000.jpg ...      one frame per action
    <out>/annotations.json                       [{id, video, instructions, actions}]

Actions: 0 STOP, 1 forward, 2 turn left, 3 turn right (dataset idx2actions).
annotations.json follows UPSTREAM's convention (streamvln_trajectory_generation.py:
`actions = [-1]`, then one action appended after each saved frame, no final STOP):
actions[k] is the action that LED TO frame k. The loader turns it back with
`actions[1:] + [0]` (vln_action_dataset.py:743), so frame k is trained on the
action taken at frame k and the last frame on STOP. Writing "action taken at
frame k, final 0" instead shifts every label one step early (fixed 2026-10-09).
A route is a list of waypoints; the agent greedily follows the geodesic to each
waypoint in turn (habitat_sim GreedyGeodesicFollower), so its path keeps the
route's shape instead of cutting straight to the goal.

    stage1/envs/streamvln-blackwell/bin/python fmt_study/render_habitat_paths.py \
        --config configs/fmt_study/render_habitat.yaml --routes <routes.json> --out <dir> --seed 0
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from g1_vln.common.provenance import RunContext, repo_root  # noqa: E402


def load_routes(path: Path):
    """Our routes.json ([{id, scene, waypoints, start_yaw, instructions}]) or an
    R2R/VLN-CE episodes file (start, rotation, reference_path, instruction)."""
    if path.suffix == ".gz":
        data = json.load(gzip.open(path))
        out = []
        for e in data["episodes"]:
            q = e["start_rotation"]  # [x, y, z, w]
            yaw = 2.0 * math.atan2(q[1], q[3])
            out.append({"id": f"{e['scene_id'].split('/')[-2]}_{e['episode_id']}",
                        "scene": e["scene_id"],
                        "waypoints": [e["start_position"]] + e.get("reference_path", [])[1:]
                                     + [e["goals"][0]["position"]],
                        "start_yaw": yaw,
                        "instructions": [e["instruction"]["instruction_text"].strip()]})
        return out
    return json.loads(path.read_text(encoding="utf-8"))


def make_sim(scene_path: str, cfg):
    import habitat_sim
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = scene_path
    sim_cfg.gpu_device_id = 0
    cam = cfg["camera"]
    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.resolution = [int(cam["height"]), int(cam["width"])]
    rgb.position = [0.0, float(cam["height_m"]), 0.0]
    rgb.hfov = float(cam["hfov_deg"])
    ag = habitat_sim.agent.AgentConfiguration()
    ag.sensor_specifications = [rgb]
    act = cfg["actions"]
    ag.action_space = {
        "move_forward": habitat_sim.agent.ActionSpec(
            "move_forward", habitat_sim.agent.ActuationSpec(amount=float(act["forward_m"]))),
        "turn_left": habitat_sim.agent.ActionSpec(
            "turn_left", habitat_sim.agent.ActuationSpec(amount=float(act["turn_deg"]))),
        "turn_right": habitat_sim.agent.ActionSpec(
            "turn_right", habitat_sim.agent.ActuationSpec(amount=float(act["turn_deg"]))),
    }
    return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [ag]))


def to_upstream(actions):
    """[a_0 .. a_{n-2}, 0] (action taken at each frame, STOP last) -> [-1, a_0 .. a_{n-2}]."""
    assert actions and actions[-1] == 0 and actions[0] != -1, actions[:3]
    return [-1] + actions[:-1]


def render_route(sim, route, cfg, out_dir: Path):
    import habitat_sim
    from PIL import Image
    agent = sim.initialize_agent(0)
    st = agent.get_state()
    st.position = np.array(route["waypoints"][0], dtype=np.float32)
    yaw = float(route["start_yaw"])
    st.rotation = habitat_sim.utils.common.quat_from_angle_axis(yaw, np.array([0.0, 1.0, 0.0]))
    agent.set_state(st)

    act = cfg["actions"]
    radius = float(act["waypoint_radius_m"])
    follower = habitat_sim.nav.GreedyGeodesicFollower(
        sim.pathfinder, agent, goal_radius=radius,
        stop_key="stop", forward_key="move_forward",
        left_key="turn_left", right_key="turn_right")
    code = {"move_forward": 1, "turn_left": 2, "turn_right": 3}

    frames_dir = out_dir / "rgb"
    frames_dir.mkdir(parents=True, exist_ok=True)
    actions, poses = [], []

    def snap():
        obs = sim.get_sensor_observations()["rgb"][..., :3]
        Image.fromarray(obs).save(frames_dir / f"{len(actions):03d}.jpg", quality=95)
        s = agent.get_state()
        poses.append({"position": [float(v) for v in s.position],
                      "rotation_xyzw": [float(s.rotation.x), float(s.rotation.y),
                                        float(s.rotation.z), float(s.rotation.w)]})

    max_steps = int(act["max_steps"])
    for wp in route["waypoints"][1:]:
        goal = np.array(wp, dtype=np.float32)
        while len(actions) < max_steps:
            try:
                a = follower.next_action_along(goal)
            except habitat_sim.errors.GreedyFollowerError:
                break
            if a is None or a == "stop":
                break
            snap()
            agent.act(a)
            actions.append(code[a])
    snap()                      # the frame on which the policy should say STOP
    actions.append(0)
    final = agent.get_state().position
    end_err = float(np.linalg.norm(np.array(final) - np.array(route["waypoints"][-1])))
    (out_dir / "poses.json").write_text(json.dumps(poses), encoding="utf-8")
    return actions, end_err


def main(argv=None) -> int:
    root = repo_root()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=root / "configs" / "fmt_study" / "render_habitat.yaml")
    p.add_argument("--routes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--results-root", type=Path, default=root / "results")
    args = p.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    np.random.seed(args.seed)

    routes = load_routes(args.routes)[: args.limit]
    scene_root = root / cfg["scene_root"]
    ctx = RunContext.open(results_root=args.results_root, subdir=cfg["results_subdir"],
                          seed=args.seed, config=cfg, config_path=args.config, root=root,
                          extra={"routes": str(args.routes), "out": str(args.out),
                                 "n_routes": len(routes)})
    images = args.out / "images"
    annotations, report = [], []
    sim, cur = None, None
    for r in routes:
        scene = str(scene_root / r["scene"])
        if scene != cur:
            if sim is not None:
                sim.close()
            sim, cur = make_sim(scene, cfg), scene
        vid = r["id"]
        actions, end_err = render_route(sim, r, cfg, images / vid)
        annotations.append({"id": vid, "video": f"images/{vid}", "instructions": r["instructions"],
                            "actions": to_upstream(actions)})
        report.append({"id": vid, "frames": len(actions), "end_error_m": round(end_err, 3)})
        print(f"  {vid:<28} {len(actions):4d} actions  end error {end_err:.2f} m", flush=True)
    if sim is not None:
        sim.close()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "annotations.json").write_text(json.dumps(annotations, indent=1), encoding="utf-8")
    ok = [x for x in report if x["end_error_m"] <= float(cfg["actions"]["max_end_error_m"])]
    ctx.write_json("render_report.json", {"routes": report, "ok": len(ok), "total": len(report)})
    print(f"\n{len(ok)}/{len(report)} routes end within {cfg['actions']['max_end_error_m']} m of their goal")
    print(f"dataset: {args.out}\n{ctx.revision_line()}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
