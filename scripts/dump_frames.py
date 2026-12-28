#!/usr/bin/env python
"""Step 1.3 gate: egocentric RGB-D frames from a camera on the G1.

Adds a camera to the robot entity through mjlab's own EntityCfg.cameras editor,
walks the corridor, and dumps RGB and float32 depth every few seconds.

Two things are checked rather than assumed:
  * the camera looks where the robot walks -- its optical axis is compared with
    the robot heading taken from the simulator;
  * depth is in metres -- the centre pixel is compared with an analytic ray cast
    through the layout's boxes. A normalised depth buffer, or a mis-posed
    camera, would fail this.

    envs/mjlab/bin/python scripts/dump_frames.py --config configs/camera_g1.yaml --seed 0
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

import mjlab  # noqa: F401,E402
import mjlab.tasks  # noqa: F401,E402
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
from mjlab.utils.spec_config import CameraCfg  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402

sys.path.insert(0, str(_REPO / "scripts"))
from play_g1 import find_latest_checkpoint, neutralise_command_randomisation  # noqa: E402


def camera_quat(pitch_deg: float) -> Tuple[float, float, float, float]:
  """Quaternion putting a MuJoCo camera on the mount body's +x axis.

  A MuJoCo camera looks down its own -z with +y up. To look along the body's
  +x with +z up, the camera axes in body coordinates are
  x_cam = right, y_cam = up, z_cam = -forward. `pitch_deg` rotates forward
  downward about the body's y axis.

  The matrix is handed to mujoco's own mat->quat conversion rather than being
  converted by hand.
  """
  p = math.radians(pitch_deg)
  forward = np.array([math.cos(p), 0.0, -math.sin(p)])
  up = np.array([math.sin(p), 0.0, math.cos(p)])
  right = np.cross(forward, up)
  mat = np.column_stack([right, up, -forward]).astype(np.float64)
  quat = np.zeros(4)
  mujoco.mju_mat2Quat(quat, mat.reshape(9))
  return tuple(float(v) for v in quat)


def fovy_from_cfg(cam_cfg: Dict[str, Any]) -> Tuple[float, float]:
  """Return (fovy_deg, fovx_deg). MuJoCo takes the vertical FOV."""
  w, h = int(cam_cfg["width"]), int(cam_cfg["height"])
  fov = float(cam_cfg["fov_deg"])
  axis = str(cam_cfg.get("fov_axis", "vertical")).lower()
  if axis == "horizontal":
    fovy = 2.0 * math.degrees(math.atan(math.tan(math.radians(fov) / 2.0) * h / w))
    fovx = fov
  elif axis == "vertical":
    fovy = fov
    fovx = 2.0 * math.degrees(math.atan(math.tan(math.radians(fov) / 2.0) * w / h))
  else:
    raise ValueError(f"fov_axis must be 'vertical' or 'horizontal', got {axis!r}")
  return fovy, fovx


def ray_box_entry(origin: np.ndarray, direction: np.ndarray,
                  center: np.ndarray, half: np.ndarray) -> Optional[float]:
  """Distance along `direction` at which the ray enters the box, or None."""
  t_near, t_far = 0.0, math.inf
  for i in range(3):
    d = float(direction[i])
    lo, hi = center[i] - half[i], center[i] + half[i]
    if abs(d) < 1e-12:
      if origin[i] < lo or origin[i] > hi:
        return None
      continue
    t0, t1 = (lo - origin[i]) / d, (hi - origin[i]) / d
    if t0 > t1:
      t0, t1 = t1, t0
    t_near, t_far = max(t_near, t0), min(t_far, t1)
    if t_near > t_far:
      return None
  return t_near if t_near >= 0.0 else None


def expected_center_depth(labels: Dict[str, Any], origin: np.ndarray,
                          forward: np.ndarray) -> Optional[float]:
  """Analytic distance from the camera to the first surface along its axis.

  Covers the layout boxes and the ground plane at z = 0, which is everything
  the scene contains besides the robot itself.
  """
  best = math.inf
  for box in labels["boxes"]:
    t = ray_box_entry(origin, forward, np.asarray(box["center"], dtype=float),
                      np.asarray(box["half"], dtype=float))
    if t is not None:
      best = min(best, t)
  if forward[2] < -1e-9:  # pointing down: the floor plane at z = 0
    best = min(best, -origin[2] / forward[2])
  return None if math.isinf(best) else best


def parse_args(argv=None) -> argparse.Namespace:
  root = repo_root()
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--config", type=Path, default=root / "configs" / "camera_g1.yaml")
  p.add_argument("--seed", type=int, default=None)
  p.add_argument("--checkpoint", type=Path, default=None)
  p.add_argument("--layout", type=Path, default=None)
  p.add_argument("--results-root", type=Path, default=root / "results")
  p.add_argument("--repo-root", type=Path, default=root)
  return p.parse_args(argv)


def main(argv=None) -> int:
  args = parse_args(argv)
  cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
  seed = args.seed if args.seed is not None else int(cfg["seed"])
  root = Path(args.repo_root)

  layout_dir = Path(args.layout) if args.layout else root / cfg["layout"]
  labels = json.loads((layout_dir / "labels.json").read_text(encoding="utf-8"))
  office_xml = layout_dir / "office.xml"

  configure_torch_backends()
  device = cfg.get("device") or ("cuda:0" if torch.cuda.is_available() else "cpu")
  task_id = cfg["task_id"]

  agent_cfg = load_rl_cfg(task_id)
  log_root = Path(cfg["log_root"])
  if not log_root.is_absolute():
    log_root = root / log_root
  ckpt = Path(args.checkpoint) if args.checkpoint else find_latest_checkpoint(
    log_root, agent_cfg.experiment_name)

  cam_cfg = cfg["camera"]
  fovy_deg, fovx_deg = fovy_from_cfg(cam_cfg)
  cam_name = cam_cfg["name"]
  quat = camera_quat(float(cam_cfg["pitch_deg"]))

  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.seed = seed
  agent_cfg.seed = seed
  env_cfg.scene.entities["office"] = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_file(str(office_xml)))

  # mjlab's own spec editor adds the camera to the robot's MJCF.
  robot_cfg = env_cfg.scene.entities["robot"]
  robot_cfg.cameras = tuple(robot_cfg.cameras) + (
    CameraCfg(name=cam_name, body=cam_cfg["mount_body"], mode="fixed",
              fovy=fovy_deg, pos=tuple(float(v) for v in cam_cfg["pos"]), quat=quat),
  )

  sim_cfg = cfg.get("sim", {})
  if sim_cfg.get("njmax") is not None:
    env_cfg.sim.njmax = int(sim_cfg["njmax"])
  if sim_cfg.get("nconmax") is not None:
    env_cfg.sim.nconmax = int(sim_cfg["nconmax"])

  # The offscreen renderer is sized from the viewer config, so the camera's
  # pixel grid has to be set there too.
  env_cfg.viewer.width = int(cam_cfg["width"])
  env_cfg.viewer.height = int(cam_cfg["height"])

  twist_cfg = env_cfg.commands["twist"]
  assert isinstance(twist_cfg, UniformVelocityCommandCfg)
  neutralise_command_randomisation(twist_cfg)

  drive = cfg["drive"]
  start = drive["start"]
  env_cfg.events["reset_base"].params["pose_range"] = {
    "x": (float(start["x"]), float(start["x"])),
    "y": (float(start["y"]), float(start["y"])),
    "z": (0.0, 0.0),
    "yaw": (float(start["yaw_rad"]), float(start["yaw_rad"])),
  }
  env_cfg.events.pop("randomize_terrain", None)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
  env.seed(seed)
  step_dt = env.step_dt

  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  cmd_term = env.command_manager.get_term("twist")
  robot = env.scene["robot"]
  renderer = env._offline_renderer  # noqa: SLF001  (mjlab exposes no public handle)
  assert renderer is not None

  # Scene.attach() prefixes every entity's names, so the camera declared as
  # `head_rgbd` on the robot is `robot/head_rgbd` in the compiled model.
  render_model = renderer._model  # noqa: SLF001
  cam_id = -1
  resolved_cam = None
  for candidate in (f"robot/{cam_name}", cam_name):
    cam_id = mujoco.mj_name2id(render_model, mujoco.mjtObj.mjOBJ_CAMERA, candidate)
    if cam_id >= 0:
      resolved_cam = candidate
      break
  # Pixels that hit nothing come back at the far clipping plane, exactly as a
  # real depth sensor reports no return for sky. Read the value from the model
  # instead of inferring it from the image.
  far_plane_m = float(render_model.vis.map.zfar * render_model.stat.extent)
  if resolved_cam is None:
    available = [mujoco.mj_id2name(render_model, mujoco.mjtObj.mjOBJ_CAMERA, i)
                 for i in range(render_model.ncam)]
    raise RuntimeError(f"Camera {cam_name!r} not in the compiled model. "
                       f"Available: {available}")

  target_x = float(labels["corridor"]["length"]) - float(drive["target"]["margin"])
  dump = cfg["dump"]
  first_step = int(round(float(dump["first_frame_after_s"]) / step_dt))
  interval = int(round(float(dump["interval_s"]) / step_dt))
  max_steps = int(round(float(drive["max_duration_s"]) / step_dt))

  ctx = RunContext.open(
    results_root=args.results_root, subdir=cfg["results_subdir"], seed=seed,
    config=cfg, config_path=args.config, root=root,
    extra={
      "layout_id": labels["layout_id"], "checkpoint": str(ckpt),
      "checkpoint_iteration": ckpt.stem.split("_")[-1],
      "camera": {"name": cam_name, "fovy_deg": fovy_deg, "fovx_deg": fovx_deg,
                 "quat_wxyz": list(quat), "mount_body": cam_cfg["mount_body"]},
      "mjlab_repo": git_revision(_REPO / "third_party" / "locomotion" / "mjlab"),
      "versions": {"torch": torch.__version__, "mujoco": mujoco.__version__},
    },
  )
  frames_dir = ctx.path("frames")
  frames_dir.mkdir(parents=True, exist_ok=True)

  print(f"camera     : {cam_name} on {cam_cfg['mount_body']}, "
        f"{cam_cfg['width']}x{cam_cfg['height']}, "
        f"fovy {fovy_deg:.1f} deg / fovx {fovx_deg:.1f} deg, "
        f"pitch {cam_cfg['pitch_deg']} deg")
  print(f"checkpoint : {ckpt.name}")
  print(f"layout     : {labels['layout_id']}, walking to x={target_x:.1f}")
  print(f"resolved   : camera id {cam_id} as '{resolved_cam}'")
  print()

  obs, _ = wrapped.reset()
  records: List[Dict[str, Any]] = []

  for step in range(max_steps):
    pos = robot.data.root_link_pos_w[0]
    x, y = float(pos[0]), float(pos[1])
    yaw = float(robot.data.heading_w[0])
    dx, dy = target_x - x, 0.0 - y
    dist = math.hypot(dx, dy)
    heading_err = math.atan2(math.sin(math.atan2(dy, dx) - yaw),
                             math.cos(math.atan2(dy, dx) - yaw))
    wz = max(-float(drive["wz_max"]),
             min(float(drive["wz_max"]), float(drive["k_yaw"]) * heading_err))
    vx = float(drive["vx_max"]) if dist > float(drive["waypoint_tol_m"]) else 0.0

    cmd_term.vel_command_b[:, 0] = vx
    cmd_term.vel_command_b[:, 1] = 0.0
    cmd_term.vel_command_b[:, 2] = wz

    with torch.inference_mode():
      action = policy(obs)
    obs, _rew, dones, _extras = wrapped.step(action)

    want = (step >= first_step and (step - first_step) % interval == 0
            and len(records) < int(dump["num_frames"]))
    if want:
      # RGB and depth come from two passes over the same synced state.
      renderer.update(env.sim.data, camera=resolved_cam)
      rgb = np.asarray(renderer.render()).copy()
      renderer.renderer.enable_depth_rendering()
      try:
        renderer.update(env.sim.data, camera=resolved_cam)
        depth = np.asarray(renderer.render()).astype(np.float32).copy()
      finally:
        renderer.renderer.disable_depth_rendering()

      # Camera world pose, read from the MjData the renderer just synced.
      rdata = renderer._data  # noqa: SLF001
      cam_pos = np.array(rdata.cam_xpos[cam_id], dtype=float)
      cam_mat = np.array(rdata.cam_xmat[cam_id], dtype=float).reshape(3, 3)
      forward = -cam_mat[:, 2]  # a MuJoCo camera looks along -z

      # Authoritative cross-check: cast the same ray with MuJoCo against the
      # compiled model. Unlike a hand-rolled box cast it sees everything the
      # renderer sees -- terrain, the robot's own links, and geometry glimpsed
      # through a doorway -- so a disagreement means the depth image is wrong,
      # not that the checker is missing a surface.
      geomid = np.zeros(1, dtype=np.int32)
      ray_dist = mujoco.mj_ray(
        render_model, rdata, cam_pos, forward,
        None, 1, -1, geomid,
      )
      ray_geom = (mujoco.mj_id2name(render_model, mujoco.mjtObj.mjOBJ_GEOM,
                                    int(geomid[0])) if geomid[0] >= 0 else None)
      ray_expected = float(ray_dist) if ray_dist >= 0 else None

      idx = len(records)
      stem = f"frame_{idx:02d}"
      import mediapy
      mediapy.write_image(str(frames_dir / f"{stem}_rgb.png"), rgb)
      np.save(frames_dir / f"{stem}_depth.npy", depth)
      if dump.get("save_depth_png", False):
        # 0 marks no return, the usual convention for 16-bit depth PNGs.
        mm = np.where(depth >= far_plane_m * 0.999, 0.0,
                      np.clip(depth * 1000.0, 0, 65535)).astype(np.uint16)
        mediapy.write_image(str(frames_dir / f"{stem}_depth_mm.png"), mm)

      h, w = depth.shape
      centre = float(depth[h // 2, w // 2])
      no_return = depth >= far_plane_m * 0.999
      expected_boxes = expected_center_depth(labels, cam_pos, forward)
      cam_yaw = math.atan2(float(forward[1]), float(forward[0]))
      mismatch = math.degrees(abs(math.atan2(math.sin(cam_yaw - yaw),
                                             math.cos(cam_yaw - yaw))))
      finite = np.isfinite(depth)
      measured = finite & ~no_return
      in_range = measured & (depth >= float(cfg["gate"]["depth_min_m"])) & (
        depth <= float(cfg["gate"]["depth_max_m"]))
      measured_count = int(measured.sum())

      rec = {
        "index": idx, "step": step, "t_s": step * step_dt, "stem": stem,
        "robot_xy": [x, y], "robot_yaw_rad": yaw,
        "camera_pos_w": cam_pos.tolist(),
        "camera_forward_w": forward.tolist(),
        "camera_height_m": float(cam_pos[2]),
        "camera_yaw_rad": cam_yaw,
        "heading_mismatch_deg": mismatch,
        "depth_center_m": centre,
        "depth_center_expected_m": ray_expected,
        "depth_center_expected_geom": ray_geom,
        "depth_center_error_m": (abs(centre - ray_expected)
                                 if ray_expected is not None else None),
        # Independent box cast over the layout only; it cannot see the robot or
        # the terrain, so it is recorded but never gated on.
        "depth_center_expected_boxes_m": expected_boxes,
        "far_plane_m": far_plane_m,
        "no_return_fraction": float(no_return.mean()),
        "depth_min_m": float(depth[measured].min()) if measured_count else None,
        "depth_max_m": float(depth[measured].max()) if measured_count else None,
        "depth_median_m": float(np.median(depth[measured])) if measured_count else None,
        # Share of the pixels that DID return a range and fall in a sane band.
        "valid_depth_fraction": (float(in_range.sum() / measured_count)
                                 if measured_count else 0.0),
        "rgb_shape": list(rgb.shape), "depth_shape": list(depth.shape),
      }
      records.append(rec)
      print(f"  {stem}  t={rec['t_s']:5.1f}s  cam z={rec['camera_height_m']:.3f} m  "
            f"heading off {mismatch:4.1f} deg  "
            f"depth centre {centre:6.2f} m (mj_ray "
            f"{ray_expected if ray_expected is None else round(ray_expected, 2)}"
            f" on {ray_geom})")

    if int(dones[0]) != 0 or len(records) >= int(dump["num_frames"]):
      break

  g = cfg["gate"]
  errs = [r["depth_center_error_m"] for r in records
          if r["depth_center_error_m"] is not None]
  checks = {
    "enough_frames": len(records) >= int(g["min_frames_checked"]),
    "camera_faces_heading": all(
      r["heading_mismatch_deg"] <= float(g["max_heading_mismatch_deg"])
      for r in records) and bool(records),
    "depth_in_metres_range": bool(records) and all(
      r["depth_min_m"] is not None
      and float(g["depth_min_m"]) <= r["depth_min_m"] <= float(g["depth_max_m"])
      and float(g["depth_min_m"]) <= r["depth_max_m"] <= float(g["depth_max_m"])
      for r in records),
    "depth_mostly_valid": bool(records) and all(
      r["valid_depth_fraction"] >= float(g["min_valid_depth_fraction"])
      for r in records),
    "no_return_bounded": bool(records) and all(
      r["no_return_fraction"] <= float(g["max_no_return_fraction"]) for r in records),
    "depth_matches_geometry": bool(errs) and max(errs) <= float(
      g["max_center_depth_error_m"]),
  }
  checks = {k: bool(v) for k, v in checks.items()}
  passed = all(checks.values())

  report = {
    "gate_passed": passed, "checks": checks, "seed": seed,
    "far_plane_m": far_plane_m,
    "camera": {"name": cam_name, "mount_body": cam_cfg["mount_body"],
               "pos_in_body": list(cam_cfg["pos"]), "quat_wxyz": list(quat),
               "pitch_deg": cam_cfg["pitch_deg"],
               "fovy_deg": fovy_deg, "fovx_deg": fovx_deg,
               "width": cam_cfg["width"], "height": cam_cfg["height"],
               "measured_height_m": {
                 "mean": float(np.mean([r["camera_height_m"] for r in records]))
                 if records else None,
                 "min": float(np.min([r["camera_height_m"] for r in records]))
                 if records else None,
                 "max": float(np.max([r["camera_height_m"] for r in records]))
                 if records else None}},
    "layout_id": labels["layout_id"],
    "frames": records,
    "frames_dir": str(frames_dir),
  }
  ctx.write_json("camera_report.json", report)

  lines = ["# Step 1.3 — egocentric RGB-D camera on the G1", "",
           ctx.revision_line(), f"run: `{ctx.run_dir.name}`  seed: {seed}",
           f"camera `{cam_name}` on `{cam_cfg['mount_body']}`, "
           f"{cam_cfg['width']}x{cam_cfg['height']}, fovy {fovy_deg:.1f}° "
           f"(fovx {fovx_deg:.1f}°), pitch {cam_cfg['pitch_deg']}°", "",
           f"far clipping plane {far_plane_m:.1f} m; pixels at that value are "
           "no-return, as on a real depth sensor", "",
           "| frame | t | cam height | heading off | depth centre | expected | "
           "depth min/max | valid | no-return |",
           "|---|---|---|---|---|---|---|---|---|"]
  for r in records:
    exp = "-" if r["depth_center_expected_m"] is None else f"{r['depth_center_expected_m']:.2f}"
    lines.append(
      f"| {r['stem']} | {r['t_s']:.1f} s | {r['camera_height_m']:.3f} m | "
      f"{r['heading_mismatch_deg']:.1f}° | {r['depth_center_m']:.2f} m | {exp} m | "
      f"{r['depth_min_m']:.2f} / {r['depth_max_m']:.2f} m | "
      f"{r['valid_depth_fraction'] * 100:.1f}% | "
      f"{r['no_return_fraction'] * 100:.1f}% |")
  lines += ["", "| check | result |", "|---|---|"]
  for name, ok in checks.items():
    lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} |")
  ctx.write_text("report.md", "\n".join(lines) + "\n")

  print()
  for name, ok in checks.items():
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
  print()
  print(f"GATE: {'PASSED' if passed else 'FAILED'}")
  print(f"results: {ctx.run_dir}")
  print(ctx.revision_line())
  wrapped.close()
  return 0 if passed else 1


if __name__ == "__main__":
  raise SystemExit(main())
