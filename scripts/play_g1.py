#!/usr/bin/env python
"""Step 1.1 gate: replay a trained G1 velocity policy on a fixed command sequence.

mjlab's own `play` opens an interactive viewer and samples random commands; it
cannot drive a scripted sequence. This script reuses mjlab's env, runner and
checkpoint loading unchanged, and only takes over the velocity command term.

Writes video, per-step telemetry and a pass/fail verdict under results/, stamped
with the commit hash and the config used (project rule 3).

    envs/mjlab/bin/python scripts/play_g1.py --config configs/play_g1.yaml --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from g1_vln.common.provenance import RunContext, git_revision, repo_root  # noqa: E402

# mjlab sets MUJOCO_GL=egl at import time, before mujoco is loaded.
import mjlab  # noqa: F401,E402
import mjlab.tasks  # noqa: F401,E402  (populates the task registry)
# Register this project's own tasks alongside mjlab's, so a config may name
# VlnG1-Velocity-Flat-Unitree-G1-Spin. Idempotent.
from g1_vln.stage1_benchmark.spin_task import register as _register_vln_tasks  # noqa: E402
_register_vln_tasks()
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
  root = repo_root()
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("--config", type=Path, default=root / "configs" / "play_g1.yaml")
  p.add_argument("--seed", type=int, default=None, help="override the config seed")
  p.add_argument(
    "--checkpoint", type=Path, default=None,
    help="model_<n>.pt to replay; default is the newest one under log_root",
  )
  p.add_argument("--results-root", type=Path, default=root / "results")
  p.add_argument("--repo-root", type=Path, default=root)
  p.add_argument(
    "--no-video", action="store_true", help="skip rendering (telemetry only)"
  )
  return p.parse_args(argv)


def find_latest_checkpoint(log_root: Path, experiment_name: str) -> Path:
  """Newest model_<n>.pt under <log_root>/<experiment_name>/<run>/, by iteration."""
  exp_dir = log_root / experiment_name
  if not exp_dir.is_dir():
    raise FileNotFoundError(
      f"No experiment directory at {exp_dir}. Train first, or pass --checkpoint."
    )
  ckpts = sorted(exp_dir.glob("*/model_*.pt"))
  if not ckpts:
    raise FileNotFoundError(f"No model_*.pt under {exp_dir}. Pass --checkpoint.")

  def iteration_of(p: Path) -> int:
    try:
      return int(p.stem.split("_")[1])
    except (IndexError, ValueError):
      return -1

  # Newest run directory first, then highest iteration inside it.
  latest_run = max(p.parent for p in ckpts)
  return max(
    (p for p in ckpts if p.parent == latest_run), key=iteration_of
  )


def build_schedule(sequence: List[Dict[str, Any]], step_dt: float):
  """Expand the phase list into one (name, vx, vy, wz) entry per control step."""
  schedule = []
  phases = []
  for phase in sequence:
    n = int(round(float(phase["duration_s"]) / step_dt))
    phases.append({
      "name": phase["name"],
      "duration_s": float(phase["duration_s"]),
      "steps": n,
      "start_step": len(schedule),
      "vx": float(phase["vx"]), "vy": float(phase["vy"]), "wz": float(phase["wz"]),
    })
    schedule.extend([(phase["name"], float(phase["vx"]), float(phase["vy"]),
                      float(phase["wz"]))] * n)
  return schedule, phases


def neutralise_command_randomisation(twist_cfg: UniformVelocityCommandCfg) -> Dict[str, Any]:
  """Make the twist command term a passive buffer we can write every step.

  `UniformVelocityCommand._resolve_command` rewrites `vel_command_b` for envs
  flagged as heading / world-frame / standing, and `_resample_command` randomises
  it on a timer. With every fraction at 0 and the resampling interval pushed past
  the run, both become no-ops and a value written before `step()` survives into
  the observation that `step()` computes.

  `heading_command` stays True: the term's __init__ rejects
  `ranges.heading is not None` together with `heading_command=False`, and
  `rel_heading_envs=0` already disables the heading override.
  """
  before = {
    "rel_standing_envs": twist_cfg.rel_standing_envs,
    "rel_heading_envs": twist_cfg.rel_heading_envs,
    "rel_world_envs": twist_cfg.rel_world_envs,
    "rel_forward_envs": twist_cfg.rel_forward_envs,
    "init_velocity_prob": twist_cfg.init_velocity_prob,
    "resampling_time_range": tuple(twist_cfg.resampling_time_range),
  }
  twist_cfg.rel_standing_envs = 0.0
  twist_cfg.rel_heading_envs = 0.0
  twist_cfg.rel_world_envs = 0.0
  twist_cfg.rel_forward_envs = 0.0
  twist_cfg.init_velocity_prob = 0.0
  twist_cfg.resampling_time_range = (1.0e9, 1.0e9)
  return before


def main(argv=None) -> int:
  args = parse_args(argv)
  cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
  seed = args.seed if args.seed is not None else int(cfg["seed"])
  root = Path(args.repo_root)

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
  if not ckpt.is_file():
    raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.seed = seed
  agent_cfg.seed = seed

  vid_cfg = cfg["video"]
  want_video = not args.no_video
  env_cfg.viewer.width = int(vid_cfg["width"])
  env_cfg.viewer.height = int(vid_cfg["height"])

  twist_cfg = env_cfg.commands["twist"]
  assert isinstance(twist_cfg, UniformVelocityCommandCfg)
  randomisation_before = neutralise_command_randomisation(twist_cfg)

  env = ManagerBasedRlEnv(
    cfg=env_cfg, device=device, render_mode="rgb_array" if want_video else None
  )
  env.seed(seed)
  step_dt = env.step_dt
  schedule, phases = build_schedule(cfg["sequence"], step_dt)

  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  cmd_term = env.command_manager.get_term("twist")
  robot = env.scene["robot"]

  print(f"checkpoint : {ckpt}")
  print(f"task       : {task_id}")
  print(f"step_dt    : {step_dt:.4f} s  ({1.0 / step_dt:.0f} Hz)")
  print(f"sequence   : {len(schedule)} steps = {len(schedule) * step_dt:.1f} s")
  print()

  obs, _ = wrapped.reset()
  frames: List[np.ndarray] = []
  telemetry: List[Dict[str, float]] = []
  render_every = int(vid_cfg.get("render_every", 1))

  terminated_at: Optional[int] = None
  termination_reason: Optional[str] = None

  for step, (phase_name, vx, vy, wz) in enumerate(schedule):
    # Written before step(): the command manager computes after physics and
    # before observations, and with randomisation neutralised it leaves this
    # value alone, so the observation this step produces carries it. The policy
    # acts on it one control step (step_dt) later.
    cmd_term.vel_command_b[:, 0] = vx
    cmd_term.vel_command_b[:, 1] = vy
    cmd_term.vel_command_b[:, 2] = wz

    with torch.inference_mode():
      action = policy(obs)
    obs, _rew, dones, _extras = wrapped.step(action)

    g = robot.data.projected_gravity_b[0]
    # projected_gravity_b is the gravity direction in the base frame; for an
    # upright base it is (0, 0, -1). The angle away from that is the base tilt.
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))
    lin_b = robot.data.root_link_lin_vel_b[0]
    ang_b = robot.data.root_link_ang_vel_b[0]
    pos_w = robot.data.root_link_pos_w[0]

    telemetry.append({
      "step": step,
      "t_s": step * step_dt,
      "phase": phase_name,
      "cmd_vx": vx, "cmd_vy": vy, "cmd_wz": wz,
      "vx": float(lin_b[0]), "vy": float(lin_b[1]), "wz": float(ang_b[2]),
      "root_x": float(pos_w[0]), "root_y": float(pos_w[1]), "root_z": float(pos_w[2]),
      "tilt_deg": tilt_deg,
      "heading_rad": float(robot.data.heading_w[0]),
    })

    if want_video and step % render_every == 0:
      frame = env.render()
      if frame is not None:
        frames.append(np.asarray(frame))

    if int(dones[0]) != 0:
      terminated_at = step
      fired = [
        name for name in env.termination_manager.active_terms
        if bool(env.termination_manager.get_term(name)[0])
      ]
      termination_reason = ",".join(fired) if fired else "unknown"
      print(f"[FAIL] terminated at step {step} (t={step * step_dt:.2f}s): "
            f"{termination_reason}")
      break

  # Per-phase tracking summary.
  phase_rows = []
  for ph in phases:
    rows = [r for r in telemetry if r["phase"] == ph["name"]]
    if not rows:
      continue
    # Skip the first 0.5 s of each phase: the command steps discontinuously and
    # the robot physically cannot track it instantly.
    settle = int(round(0.5 / step_dt))
    steady = rows[settle:] or rows
    phase_rows.append({
      "name": ph["name"],
      "duration_s": ph["duration_s"],
      "steps_executed": len(rows),
      "cmd_vx": ph["vx"], "cmd_vy": ph["vy"], "cmd_wz": ph["wz"],
      "mean_vx": float(np.mean([r["vx"] for r in steady])),
      "mean_wz": float(np.mean([r["wz"] for r in steady])),
      "mean_abs_err_vx": float(np.mean([abs(r["vx"] - ph["vx"]) for r in steady])),
      "mean_abs_err_wz": float(np.mean([abs(r["wz"] - ph["wz"]) for r in steady])),
      "max_tilt_deg": float(np.max([r["tilt_deg"] for r in rows])),
      "min_root_z": float(np.min([r["root_z"] for r in rows])),
    })

  gate_cfg = cfg["gate"]
  max_tilt = max((r["tilt_deg"] for r in telemetry), default=float("inf"))
  min_z = min((r["root_z"] for r in telemetry), default=0.0)

  # Path length, not net displacement: the curve phase comes back on itself, so
  # net displacement would understate how far the robot actually walked.
  path_length = float(sum(
    math.hypot(b["root_x"] - a["root_x"], b["root_y"] - a["root_y"])
    for a, b in zip(telemetry, telemetry[1:])
  ))

  # Tracking is judged only where a command was actually given.
  moving_vx = [r for r in phase_rows if abs(r["cmd_vx"]) > 1e-6]
  moving_wz = [r for r in phase_rows if abs(r["cmd_wz"]) > 1e-6]
  worst_err_vx = max((r["mean_abs_err_vx"] for r in moving_vx), default=0.0)
  worst_err_wz = max((r["mean_abs_err_wz"] for r in moving_wz), default=0.0)

  checks = {
    "completed_full_sequence": len(telemetry) == len(schedule),
    "no_early_termination": terminated_at is None
    or bool(gate_cfg.get("allow_early_termination", False)),
    "upright": max_tilt <= float(gate_cfg["max_tilt_deg"]),
    "root_height_maintained": min_z >= float(gate_cfg["min_root_height_m"]),
    "tracks_linear_command": worst_err_vx <= float(gate_cfg["max_mean_abs_err_vx"]),
    "tracks_angular_command": worst_err_wz <= float(gate_cfg["max_mean_abs_err_wz"]),
    "actually_walked": path_length >= float(gate_cfg["min_path_length_m"]),
  }
  passed = all(checks.values())

  ctx = RunContext.open(
    results_root=args.results_root,
    subdir=cfg["results_subdir"],
    seed=seed,
    config=cfg,
    config_path=args.config,
    root=root,
    extra={
      "checkpoint": str(ckpt),
      "checkpoint_iteration": ckpt.stem.split("_")[-1],
      "task_id": task_id,
      "device": device,
      "step_dt": step_dt,
      "mjlab_repo": git_revision(_REPO / "third_party" / "locomotion" / "mjlab"),
      "twist_randomisation_before_override": randomisation_before,
      "versions": {
        "torch": torch.__version__,
        "mujoco": __import__("mujoco").__version__,
        "warp": __import__("warp").config.version,
      },
    },
  )

  video_path = None
  if want_video and frames:
    import mediapy

    video_path = ctx.path(vid_cfg["filename"])
    mediapy.write_video(str(video_path), frames, fps=round(1.0 / step_dt / render_every))

  report = {
    "gate_passed": passed,
    "checks": checks,
    "seed": seed,
    "steps_executed": len(telemetry),
    "steps_planned": len(schedule),
    "duration_executed_s": len(telemetry) * step_dt,
    "terminated_at_step": terminated_at,
    "termination_reason": termination_reason,
    "max_tilt_deg": max_tilt,
    "min_root_height_m": min_z,
    "path_length_m": path_length,
    "worst_mean_abs_err_vx": worst_err_vx,
    "worst_mean_abs_err_wz": worst_err_wz,
    "net_displacement_m": float(
      np.hypot(telemetry[-1]["root_x"] - telemetry[0]["root_x"],
               telemetry[-1]["root_y"] - telemetry[0]["root_y"])
    ) if telemetry else 0.0,
    "phases": phase_rows,
    "video": str(video_path) if video_path else None,
  }
  report_net = report["net_displacement_m"]
  ctx.write_json("play_report.json", report)
  with ctx.path("telemetry.jsonl").open("w", encoding="utf-8") as fh:
    for row in telemetry:
      fh.write(json.dumps(row) + "\n")

  lines = [
    "# Step 1.1 — G1 scripted velocity replay", "",
    ctx.revision_line(),
    f"run: `{ctx.run_dir.name}`  seed: {seed}",
    f"checkpoint: `{ckpt.name}` from `{ckpt.parent.name}`",
    f"mjlab: `{(ctx.extra['mjlab_repo'] or {}).get('commit_short')}`", "",
    "| phase | cmd vx | mean vx | |err| vx | cmd wz | mean wz | |err| wz | max tilt | min z |",
    "|---|---|---|---|---|---|---|---|---|",
  ]
  for r in phase_rows:
    lines.append(
      "| {name} | {cmd_vx:.2f} | {mean_vx:.2f} | {mean_abs_err_vx:.3f} | "
      "{cmd_wz:.2f} | {mean_wz:.2f} | {mean_abs_err_wz:.3f} | "
      "{max_tilt_deg:.1f}° | {min_root_z:.3f} |".format(**r)
    )
  lines += ["", "| check | result |", "|---|---|"]
  for name, ok in checks.items():
    lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} |")
  ctx.write_text("report.md", "\n".join(lines) + "\n")

  print()
  for r in phase_rows:
    print("  {name:<16} cmd vx={cmd_vx:+.2f} -> {mean_vx:+.2f} (|err| {mean_abs_err_vx:.3f})  "
          "cmd wz={cmd_wz:+.2f} -> {mean_wz:+.2f} (|err| {mean_abs_err_wz:.3f})  "
          "max tilt {max_tilt_deg:.1f} deg".format(**r))
  print()
  print(f"  path length {path_length:.2f} m, net displacement "
        f"{report_net:.2f} m, max tilt {max_tilt:.1f} deg, min root z {min_z:.3f} m")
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
