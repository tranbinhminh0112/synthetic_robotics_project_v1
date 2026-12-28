#!/usr/bin/env python
"""Step 1.2 gate: drive the trained G1 velocity policy through an office layout.

The office MJCF is attached to the same mjlab env the policy was trained in, as
a Fixed Non-articulated entity -- the combination mjlab's own Entity docstring
lists for walls and tables. Running in the training stack is what keeps the
observation layout, joint order and PD gains identical; rebuilding the robot in
plain MuJoCo would mean matching all three by hand.

A proportional waypoint follower turns the route into (vx, vy, wz), the same
interface the VLN models will drive later.

    envs/mjlab/bin/python scripts/drive_g1_in_office.py --config configs/drive_g1_office.yaml --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from g1_vln.common.provenance import RunContext, git_revision, repo_root  # noqa: E402

import mjlab  # noqa: F401,E402  (sets MUJOCO_GL before mujoco loads)
import mjlab.tasks  # noqa: F401,E402  (populates the task registry)
# Register this project's own tasks alongside mjlab's, so a config may name
# VlnG1-Velocity-Flat-Unitree-G1-Spin. Idempotent.
from g1_vln.stage1_benchmark.spin_task import register as _register_vln_tasks  # noqa: E402
_register_vln_tasks()
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mjlab.entity import EntityCfg  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402

sys.path.insert(0, str(_REPO / "scripts"))
from play_g1 import find_latest_checkpoint, neutralise_command_randomisation  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
  root = repo_root()
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("--config", type=Path, default=root / "configs" / "drive_g1_office.yaml")
  p.add_argument("--seed", type=int, default=None)
  p.add_argument("--checkpoint", type=Path, default=None)
  p.add_argument("--layout", type=Path, default=None,
                 help="layout directory holding office.xml and labels.json")
  p.add_argument("--results-root", type=Path, default=root / "results")
  p.add_argument("--repo-root", type=Path, default=root)
  p.add_argument("--no-video", action="store_true")
  return p.parse_args(argv)


def resolve_route(labels: Dict[str, Any], route_cfg: List[Dict[str, Any]]
                  ) -> List[Dict[str, Any]]:
  """Turn the config's route entries into (x, y) targets on the corridor centre."""
  rooms = labels["rooms"]
  corridor_length = float(labels["corridor"]["length"])
  out = []
  for item in route_cfg:
    kind = item["type"]
    if kind == "corridor_x":
      x, label = float(item["value"]), f"corridor_x={item['value']}"
    elif kind == "corridor_end":
      margin = float(item.get("margin", 0.9))
      x, label = corridor_length - margin, "corridor_end"
    elif kind == "door":
      ref = item["room"]
      room = rooms[int(ref)] if isinstance(ref, int) else next(
        r for r in rooms if r["name"] == ref
      )
      x, label = float(room["door"]["center"][0]), f"door:{room['name']}"
    else:
      raise ValueError(f"Unknown route entry type: {kind}")
    out.append({"label": label, "x": x, "y": 0.0})
  return out


def wall_report(labels: Dict[str, Any], x: float, y: float) -> Tuple[bool, float]:
  """Is (x, y) inside a box, and how far is it from the nearest box face?

  Distance is 0 inside a box, otherwise the Euclidean distance to its boundary.
  """
  inside = False
  best = float("inf")
  for box in labels["boxes"]:
    cx, cy, _ = box["center"]
    hx, hy, _ = box["half"]
    dx = abs(x - cx) - hx
    dy = abs(y - cy) - hy
    if dx <= 0.0 and dy <= 0.0:
      inside = True
      best = 0.0
      continue
    d = math.hypot(max(dx, 0.0), max(dy, 0.0))
    best = min(best, d)
  return inside, best


def camera_position(lookat: Tuple[float, float, float], distance: float,
                    azimuth_deg: float, elevation_deg: float) -> Tuple[float, float, float]:
  """MuJoCo free/tracking camera position for a given lookat and orbit angles.

  The camera looks along `forward`; its position is the lookat pulled back by
  `distance` along that direction. A negative elevation therefore puts the
  camera above the target, which is what the task configs use.
  """
  az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
  fx, fy, fz = math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)
  return (lookat[0] - distance * fx, lookat[1] - distance * fy,
          lookat[2] - distance * fz)


def segment_hits_box(p0: Tuple[float, float, float], p1: Tuple[float, float, float],
                     center: Tuple[float, float, float],
                     half: Tuple[float, float, float]) -> bool:
  """Slab test: does the segment p0->p1 intersect this axis-aligned box?"""
  t_near, t_far = 0.0, 1.0
  for i in range(3):
    d = p1[i] - p0[i]
    lo, hi = center[i] - half[i], center[i] + half[i]
    if abs(d) < 1e-12:
      if p0[i] < lo or p0[i] > hi:
        return False
      continue
    t0, t1 = (lo - p0[i]) / d, (hi - p0[i]) / d
    if t0 > t1:
      t0, t1 = t1, t0
    t_near, t_far = max(t_near, t0), min(t_far, t1)
    if t_near > t_far:
      return False
  return True


def camera_is_blocked(labels: Dict[str, Any], robot_xyz: Tuple[float, float, float],
                      cam_cfg: Dict[str, Any]) -> bool:
  """Would a wall sit between the tracking camera and the robot?

  Approximate: the tracking camera looks at the body it follows, which sits a
  little above the root. Using the root is close enough to catch the case this
  exists for -- a side camera buried behind a 2.5 m corridor wall.
  """
  cam = camera_position(robot_xyz, float(cam_cfg["distance"]),
                        float(cam_cfg["azimuth"]), float(cam_cfg["elevation"]))
  for box in labels["boxes"]:
    if box["kind"] != "wall":
      continue
    if segment_hits_box(cam, robot_xyz, tuple(box["center"]), tuple(box["half"])):
      return True
  return False


def main(argv=None) -> int:
  args = parse_args(argv)
  cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
  seed = args.seed if args.seed is not None else int(cfg["seed"])
  root = Path(args.repo_root)

  layout_dir = Path(args.layout) if args.layout else root / cfg["layout"]
  office_xml = layout_dir / "office.xml"
  labels = json.loads((layout_dir / "labels.json").read_text(encoding="utf-8"))
  if not office_xml.is_file():
    raise FileNotFoundError(f"No office.xml in {layout_dir}. Run generate_layout.py.")

  configure_torch_backends()
  device = cfg.get("device") or ("cuda:0" if torch.cuda.is_available() else "cpu")
  task_id = cfg["task_id"]

  agent_cfg = load_rl_cfg(task_id)
  log_root = Path(cfg["log_root"])
  if not log_root.is_absolute():
    log_root = root / log_root
  ckpt = Path(args.checkpoint) if args.checkpoint else find_latest_checkpoint(
    log_root, agent_cfg.experiment_name
  )

  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.seed = seed
  agent_cfg.seed = seed

  # The office: walls and furniture, no joints, no actuators, no floor.
  env_cfg.scene.entities["office"] = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_file(str(office_xml))
  )

  sim_cfg = cfg.get("sim", {})
  if sim_cfg.get("njmax") is not None:
    env_cfg.sim.njmax = int(sim_cfg["njmax"])
  if sim_cfg.get("nconmax") is not None:
    env_cfg.sim.nconmax = int(sim_cfg["nconmax"])

  vid_cfg = cfg["video"]
  want_video = not args.no_video
  env_cfg.viewer.width = int(vid_cfg["width"])
  env_cfg.viewer.height = int(vid_cfg["height"])
  for field, value in (vid_cfg.get("camera") or {}).items():
    setattr(env_cfg.viewer, field, float(value))
  env_cfg.viewer.max_extra_envs = 0

  twist_cfg = env_cfg.commands["twist"]
  assert isinstance(twist_cfg, UniformVelocityCommandCfg)
  neutralise_command_randomisation(twist_cfg)

  # Deterministic start pose. reset_root_state_uniform adds the sampled pose to
  # the default root state and the env origin, so a degenerate range is a point.
  start = cfg["start"]
  env_cfg.events["reset_base"].params["pose_range"] = {
    "x": (float(start["x"]), float(start["x"])),
    "y": (float(start["y"]), float(start["y"])),
    "z": (0.0, 0.0),
    "yaw": (float(start["yaw_rad"]), float(start["yaw_rad"])),
  }
  # The play config adds a terrain randomiser; with a fixed office it would move
  # the ground out from under the layout.
  env_cfg.events.pop("randomize_terrain", None)

  env = ManagerBasedRlEnv(
    cfg=env_cfg, device=device, render_mode="rgb_array" if want_video else None
  )
  env.seed(seed)
  step_dt = env.step_dt

  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  cmd_term = env.command_manager.get_term("twist")
  robot = env.scene["robot"]

  route = resolve_route(labels, cfg["route"])
  c = cfg["controller"]
  max_steps = int(round(float(c["max_duration_s"]) / step_dt))

  print(f"layout     : {layout_dir.name}  "
        f"(corridor {labels['corridor']['length']:.1f} m, {len(labels['rooms'])} rooms)")
  print(f"checkpoint : {ckpt.name} from {ckpt.parent.name}")
  print(f"start      : ({start['x']:.2f}, {start['y']:.2f}) yaw {start['yaw_rad']:.2f}")
  print("route      : " + " -> ".join(f"{w['label']}@x={w['x']:.1f}" for w in route))
  print()

  obs, _ = wrapped.reset()
  frames: List[np.ndarray] = []
  telemetry: List[Dict[str, Any]] = []
  render_every = int(vid_cfg.get("render_every", 1))

  wp_idx = 0
  reached: List[Dict[str, Any]] = []
  terminated_at: Optional[int] = None
  termination_reason: Optional[str] = None
  penetrations: List[Dict[str, Any]] = []
  min_clearance = float("inf")
  cam_cfg = vid_cfg.get("camera") or {}
  occluded_steps = 0

  for step in range(max_steps):
    pos = robot.data.root_link_pos_w[0]
    x, y = float(pos[0]), float(pos[1])
    yaw = float(robot.data.heading_w[0])

    if wp_idx >= len(route):
      break
    target = route[wp_idx]
    dx, dy = target["x"] - x, target["y"] - y
    dist = math.hypot(dx, dy)
    if dist <= float(c["waypoint_tol_m"]):
      reached.append({"label": target["label"], "step": step, "t_s": step * step_dt,
                      "at": [x, y]})
      print(f"  reached {target['label']} at t={step * step_dt:5.1f}s  "
            f"({x:.2f}, {y:.2f})")
      wp_idx += 1
      continue

    heading_err = math.atan2(math.sin(math.atan2(dy, dx) - yaw),
                             math.cos(math.atan2(dy, dx) - yaw))
    wz = max(-float(c["wz_max"]), min(float(c["wz_max"]),
                                      float(c["k_yaw"]) * heading_err))
    # Walk at full speed only when roughly facing the target, and ease off near it.
    face = max(0.0, 1.0 - abs(heading_err) / max(1e-6, float(c["heading_full_speed_rad"])))
    near = min(1.0, dist / max(1e-6, float(c["slow_radius_m"])))
    vx = float(c["vx_max"]) * face * near

    cmd_term.vel_command_b[:, 0] = vx
    cmd_term.vel_command_b[:, 1] = 0.0
    cmd_term.vel_command_b[:, 2] = wz

    with torch.inference_mode():
      action = policy(obs)
    obs, _rew, dones, _extras = wrapped.step(action)

    g = robot.data.projected_gravity_b[0]
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))
    pos = robot.data.root_link_pos_w[0]
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    inside, clearance = wall_report(labels, x, y)
    min_clearance = min(min_clearance, clearance)
    blocked = bool(cam_cfg) and camera_is_blocked(labels, (x, y, z), cam_cfg)
    if blocked:
      occluded_steps += 1
    if inside:
      penetrations.append({"step": step, "t_s": step * step_dt, "at": [x, y]})

    telemetry.append({
      "step": step, "t_s": step * step_dt, "waypoint": target["label"],
      "cmd_vx": vx, "cmd_wz": wz, "heading_err_rad": heading_err,
      "vx": float(robot.data.root_link_lin_vel_b[0][0]),
      "wz": float(robot.data.root_link_ang_vel_b[0][2]),
      "root_x": x, "root_y": y, "root_z": z,
      "yaw": float(robot.data.heading_w[0]),
      "tilt_deg": tilt_deg, "wall_clearance_m": clearance, "inside_box": inside,
      "camera_blocked": blocked,
    })

    if want_video and step % render_every == 0:
      frame = env.render()
      if frame is not None:
        frames.append(np.asarray(frame))

    if int(dones[0]) != 0:
      terminated_at = step
      fired = [n for n in env.termination_manager.active_terms
               if bool(env.termination_manager.get_term(n)[0])]
      termination_reason = ",".join(fired) if fired else "unknown"
      print(f"  [FAIL] terminated at t={step * step_dt:.2f}s: {termination_reason}")
      break

  path_length = float(sum(
    math.hypot(b["root_x"] - a["root_x"], b["root_y"] - a["root_y"])
    for a, b in zip(telemetry, telemetry[1:])
  ))
  max_tilt = max((r["tilt_deg"] for r in telemetry), default=float("inf"))
  min_z = min((r["root_z"] for r in telemetry), default=0.0)
  gate_cfg = cfg["gate"]

  occluded_fraction = (occluded_steps / len(telemetry)) if telemetry else 1.0

  # Sample the rendered frames: a camera buried in a wall gives a flat image.
  frame_std = None
  if frames:
    sample = frames[:: max(1, len(frames) // 20)]
    frame_std = float(np.mean([np.asarray(f, dtype=np.float32).std() for f in sample]))

  checks = {
    "no_early_termination": terminated_at is None,
    "all_waypoints_reached": (len(reached) == len(route))
    if gate_cfg.get("require_all_waypoints", True) else True,
    "upright": max_tilt <= float(gate_cfg["max_tilt_deg"]),
    "root_height_maintained": min_z >= float(gate_cfg["min_root_height_m"]),
    "no_wall_penetration": (not penetrations)
    if gate_cfg.get("no_wall_penetration", True) else True,
    "kept_wall_clearance": min_clearance >= float(gate_cfg["min_wall_clearance_m"]),
    "video_shows_scene": (frame_std is None and not want_video)
    or (frame_std is not None and frame_std >= float(gate_cfg["min_frame_pixel_std"])),
    "robot_visible_to_camera": occluded_fraction
    <= float(gate_cfg["max_camera_occluded_fraction"]),
  }
  passed = all(checks.values())

  ctx = RunContext.open(
    results_root=args.results_root, subdir=cfg["results_subdir"], seed=seed,
    config=cfg, config_path=args.config, root=root,
    extra={
      "layout_dir": str(layout_dir), "layout_id": labels["layout_id"],
      "checkpoint": str(ckpt), "checkpoint_iteration": ckpt.stem.split("_")[-1],
      "task_id": task_id, "device": device, "step_dt": step_dt,
      "mjlab_repo": git_revision(_REPO / "third_party" / "locomotion" / "mjlab"),
      "versions": {"torch": torch.__version__, "mujoco": mujoco.__version__,
                   "warp": __import__("warp").config.version},
    },
  )

  video_path = None
  if want_video and frames:
    import mediapy
    video_path = ctx.path(vid_cfg["filename"])
    mediapy.write_video(str(video_path), frames,
                        fps=round(1.0 / step_dt / render_every))

  report = {
    "gate_passed": passed, "checks": checks, "seed": seed,
    "layout_id": labels["layout_id"],
    "route": route, "waypoints_reached": reached,
    "steps_executed": len(telemetry),
    "duration_s": len(telemetry) * step_dt,
    "path_length_m": path_length,
    "max_tilt_deg": max_tilt, "min_root_height_m": min_z,
    "min_wall_clearance_m": min_clearance,
    "frame_pixel_std": frame_std,
    "camera_occluded_fraction": occluded_fraction,
    "wall_penetration_steps": penetrations[:50],
    "terminated_at_step": terminated_at, "termination_reason": termination_reason,
    "video": str(video_path) if video_path else None,
  }
  ctx.write_json("drive_report.json", report)
  with ctx.path("telemetry.jsonl").open("w", encoding="utf-8") as fh:
    for row in telemetry:
      fh.write(json.dumps(row) + "\n")

  lines = ["# Step 1.2 — G1 driven through an office layout", "",
           ctx.revision_line(),
           f"run: `{ctx.run_dir.name}`  seed: {seed}",
           f"layout: `{labels['layout_id']}`  checkpoint: `{ckpt.name}`", "",
           "| waypoint | reached at |", "|---|---|"]
  for w in route:
    hit = next((r for r in reached if r["label"] == w["label"]), None)
    lines.append(f"| {w['label']} (x={w['x']:.1f}) | "
                 + (f"{hit['t_s']:.1f} s" if hit else "**not reached**") + " |")
  lines += ["",
            f"duration {len(telemetry) * step_dt:.1f} s, path {path_length:.2f} m, "
            f"max tilt {max_tilt:.1f}°, min clearance {min_clearance:.3f} m", "",
            "| check | result |", "|---|---|"]
  for name, ok in checks.items():
    lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} |")
  ctx.write_text("report.md", "\n".join(lines) + "\n")

  print()
  print(f"  duration {len(telemetry) * step_dt:.1f} s, path {path_length:.2f} m, "
        f"max tilt {max_tilt:.1f} deg, min wall clearance {min_clearance:.3f} m")
  print()
  for name, ok in checks.items():
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
  print()
  print(f"GATE: {'PASSED' if passed else 'FAILED'}")
  print(f"results: {ctx.run_dir}")
  if video_path:
    print(f"video  : {video_path}  ({len(frames)} frames)")
  print(ctx.revision_line())

  wrapped.close()
  return 0 if passed else 1


if __name__ == "__main__":
  raise SystemExit(main())
