#!/usr/bin/env python
"""Stage 2 step 1: record raw egocentric clips with ground truth.

The robot is driven by the A* oracle, so every clip is a recording of a correct
traversal rather than of a policy failure. Each frame is written in four
modalities from the SAME simulator state -- RGB, metric depth, segmentation and
Canny edge -- because Cosmos takes those as control inputs, and the camera pose
is logged alongside because the whole point of the later check is to ask whether
the generated video kept that geometry.

Depth is written twice on purpose: float32 metres for the geometry check, and a
normalised 8-bit video for Cosmos, which consumes a depth *video*. Mixing the
two up would silently feed millimetres-as-metres into the comparison.

    envs/mjlab/bin/python stage2/record_clips.py --config configs/stage2_record.yaml --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "src"))

from g1_vln.common.provenance import RunContext, repo_root  # noqa: E402

import cv2  # noqa: E402
import mediapy  # noqa: E402
import mujoco  # noqa: E402
import torch  # noqa: E402

from adapters.base import Observation  # noqa: E402
from adapters.oracle import OracleAdapter  # noqa: E402
from benchmark.runner import EpisodeRunner  # noqa: E402


def segmentation_colour(seg: np.ndarray) -> np.ndarray:
    """Colourise MuJoCo's (H, W, 2) [objid, objtype] segmentation.

    A fixed hash per object id, so the same geom keeps the same colour across
    frames and across clips -- Cosmos conditions on these as masks, and a
    palette that flickers would be worse than no segmentation at all.
    """
    objid = seg[..., 0].astype(np.int64)
    out = np.zeros((*objid.shape, 3), dtype=np.uint8)
    valid = objid >= 0
    if valid.any():
        ids = objid[valid]
        out[..., 0][valid] = ((ids * 73 + 41) % 256).astype(np.uint8)
        out[..., 1][valid] = ((ids * 151 + 97) % 256).astype(np.uint8)
        out[..., 2][valid] = ((ids * 211 + 13) % 256).astype(np.uint8)
    return out


def canny_edge(rgb: np.ndarray, low: int, high: int) -> np.ndarray:
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(grey, low, high)
    return np.repeat(edge[..., None], 3, axis=2)


def depth_to_video_frame(depth_m: np.ndarray, max_m: float) -> np.ndarray:
    """Normalised 8-bit depth for Cosmos. No-return becomes the far end."""
    d = np.nan_to_num(depth_m, nan=max_m, posinf=max_m)
    d = np.clip(d, 0.0, max_m) / max_m
    g = (d * 255.0).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


class ClipRecorder:
    """Drives one episode with the oracle and writes every modality."""

    def __init__(self, runner: EpisodeRunner, cfg: Dict[str, Any]) -> None:
        self.r = runner
        self.cfg = cfg
        self.clip = cfg["clip"]
        self.mod = cfg["modalities"]

    def _render_all(self):
        """RGB, metric depth and segmentation from one simulator state."""
        rend = self.r.renderer
        rend.update(self.r.env.sim.data, camera=self.r.cam_name)
        rgb = np.asarray(rend.render()).copy()

        depth = None
        if self.mod.get("depth", True):
            rend.renderer.enable_depth_rendering()
            try:
                rend.update(self.r.env.sim.data, camera=self.r.cam_name)
                depth = np.asarray(rend.render()).astype(np.float32).copy()
            finally:
                rend.renderer.disable_depth_rendering()
            depth[depth >= self.r.far_plane_m * 0.999] = np.nan

        seg = None
        if self.mod.get("segmentation", True):
            rend.renderer.enable_segmentation_rendering()
            try:
                rend.update(self.r.env.sim.data, camera=self.r.cam_name)
                seg = np.asarray(rend.render()).copy()
            finally:
                rend.renderer.disable_segmentation_rendering()

        # Camera pose from the MjData the renderer just synced.
        rdata = rend._data  # noqa: SLF001
        cam_pos = np.array(rdata.cam_xpos[self.r.cam_id], dtype=float)
        cam_mat = np.array(rdata.cam_xmat[self.r.cam_id], dtype=float).reshape(3, 3)
        return rgb, depth, seg, cam_pos, cam_mat

    def record(self, episode: Dict[str, Any], adapter: OracleAdapter,
               out_root: Path) -> List[Dict[str, Any]]:
        """Drive the whole episode and cut it into consecutive clips.

        The first version kept only the first `max_frames` of each episode, so
        14 episodes gave ~70 s of video against a 1-2 h target. Now every frame
        of the run is kept: a clip is written as soon as it holds `max_frames`,
        and the remainder is kept if it is at least the gate's minimum.
        """
        start = episode["start"]
        self.r.env.event_manager.get_term_cfg("reset_base").params["pose_range"] = {
            "x": (float(start["position_xy"][0]), float(start["position_xy"][0])),
            "y": (float(start["position_xy"][1]), float(start["position_xy"][1])),
            "z": (0.0, 0.0),
            "yaw": (float(start["yaw_rad"]), float(start["yaw_rad"])),
        }
        obs_t, _ = self.r.wrapped.reset()
        spawn = self.r.robot.data.root_link_pos_w[0]
        if math.dist((float(spawn[0]), float(spawn[1])),
                     tuple(start["position_xy"])) > 0.25:
            raise RuntimeError(f"{episode['episode_id']}: reset did not take effect")

        adapter.set_route(episode["reference_path"]["waypoints_xy"],
                          episode["goal"]["position_xy"])
        adapter.reset(episode["instruction"])

        every = int(self.clip["record_every"])
        warmup = int(self.clip["warmup_steps"])
        max_frames = int(self.clip["max_frames"])
        min_frames = int(self.cfg["gate"]["min_frames_per_clip"])
        buf = self._empty_buffer()
        metas: List[Dict[str, Any]] = []
        terminated = "max_steps"

        for step in range(int(self.clip["max_steps"])):
            pos = self.r.robot.data.root_link_pos_w[0]
            x, y = float(pos[0]), float(pos[1])
            yaw = float(self.r.robot.data.heading_w[0])
            observation = Observation(
                rgb=None, depth=None, step_index=step, t_s=step * self.r.step_dt,
                position_xy=(x, y), yaw_rad=yaw,
                speed_mps=float(self.r.robot.data.root_link_lin_vel_b[0][0]))
            cmd = adapter.step(observation)
            if cmd.stop:
                terminated = "goal"
                break

            self.r.cmd_term.vel_command_b[:, 0] = cmd.vx
            self.r.cmd_term.vel_command_b[:, 1] = cmd.vy
            self.r.cmd_term.vel_command_b[:, 2] = cmd.yaw_rate
            with torch.inference_mode():
                action = self.r.locomotion(obs_t)
            obs_t, _rew, dones, _ = self.r.wrapped.step(action)

            if step >= warmup and (step - warmup) % every == 0:
                rgb, depth, seg, cam_pos, cam_mat = self._render_all()
                buf["rgb"].append(rgb)
                if depth is not None:
                    buf["depth"].append(depth)
                if seg is not None:
                    buf["seg"].append(segmentation_colour(seg))
                if self.mod.get("edge", True):
                    buf["edge"].append(canny_edge(rgb, int(self.mod["canny_low"]),
                                                  int(self.mod["canny_high"])))
                T = np.eye(4)
                T[:3, :3] = cam_mat
                T[:3, 3] = cam_pos
                buf["pose"].append(T)
                buf["xy"].append([x, y]); buf["yaw"].append(yaw)
                buf["t"].append(step * self.r.step_dt)
                if len(buf["rgb"]) >= max_frames:
                    metas.append(self._write_clip(episode, buf, out_root, len(metas),
                                                  "frame_budget"))
                    buf = self._empty_buffer()

            if int(dones[0]) != 0:
                terminated = "terminated"
                break

        if len(buf["rgb"]) >= min_frames:
            metas.append(self._write_clip(episode, buf, out_root, len(metas), terminated))
        if not metas:
            raise RuntimeError(f"{episode['episode_id']}: no clip of >= {min_frames} frames")
        for m in metas:
            m["episode_termination"] = terminated
        return metas

    @staticmethod
    def _empty_buffer() -> Dict[str, list]:
        return {"rgb": [], "depth": [], "seg": [], "edge": [], "pose": [],
                "xy": [], "yaw": [], "t": []}

    def _write_clip(self, episode: Dict[str, Any], buf: Dict[str, list],
                    out_root: Path, index: int, end: str) -> Dict[str, Any]:
        out_dir = out_root / f"{episode['episode_id']}_c{index:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        fps = int(self.clip["fps"])
        mediapy.write_video(str(out_dir / "rgb.mp4"), buf["rgb"], fps=fps)
        if buf["depth"]:
            np.save(out_dir / "depth_m.npy", np.stack(buf["depth"]).astype(np.float32))
            mediapy.write_video(
                str(out_dir / "depth.mp4"),
                [depth_to_video_frame(d, float(self.mod["depth_vis_max_m"]))
                 for d in buf["depth"]], fps=fps)
        if buf["seg"]:
            mediapy.write_video(str(out_dir / "segmentation.mp4"), buf["seg"], fps=fps)
        if buf["edge"]:
            mediapy.write_video(str(out_dir / "edge.mp4"), buf["edge"], fps=fps)

        np.savez(out_dir / "poses.npz", camera_T_world=np.stack(buf["pose"]),
                 robot_xy=np.asarray(buf["xy"]), robot_yaw=np.asarray(buf["yaw"]),
                 times_s=np.asarray(buf["t"]), intrinsics=self.r.intrinsics)

        xy = np.asarray(buf["xy"])
        traj_len = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1))) if len(xy) > 1 else 0.0
        meta = {
            "clip_id": out_dir.name,
            "clip_index": index,
            "episode_id": episode["episode_id"],
            "layout_id": episode["layout_id"],
            "instruction": episode["instruction"],
            "goal": episode["goal"],
            "frames": len(buf["rgb"]), "fps": fps,
            "record_every": int(self.clip["record_every"]),
            "sim_hz": round(1.0 / self.r.step_dt),
            "duration_s": round(len(buf["rgb"]) / fps, 3),
            "t_start_s": round(buf["t"][0], 3), "t_end_s": round(buf["t"][-1], 3),
            "trajectory_length_m": round(traj_len, 3),
            "termination": end,
            "camera": {"width": int(self.cfg["camera"]["width"]),
                       "height": int(self.cfg["camera"]["height"]),
                       "fovx_deg": self.r.fovx_deg, "fovy_deg": self.r.fovy_deg,
                       "intrinsics": self.r.intrinsics.tolist()},
            "modalities": {k: bool(v) for k, v in self.mod.items()
                           if isinstance(v, bool)},
            "depth_units": "metres, float32 in depth_m.npy; depth.mp4 is "
                           f"0..{self.mod['depth_vis_max_m']} m normalised to 0..255",
            "pose_convention": "camera_T_world is 4x4 world-from-camera; a MuJoCo "
                               "camera looks along its own -z with +y up",
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n",
                                           encoding="utf-8")
        return meta


def parse_args(argv=None) -> argparse.Namespace:
    root = repo_root()
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path,
                   default=root / "configs" / "stage2_record.yaml")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--shard", type=int, default=0, help="this worker's index, 0-based")
    p.add_argument("--num-shards", type=int, default=1,
                   help="split the route manifest round-robin across workers")
    p.add_argument("--skip-done", action="store_true",
                   help="skip episodes that already have a _c00 clip with meta.json")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--manifest", type=Path, default=None, help="override the config's episode manifest")
    p.add_argument("--results-root", type=Path, default=root / "results")
    p.add_argument("--repo-root", type=Path, default=root)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else int(cfg["seed"])
    root = Path(args.repo_root)
    out_root = Path(args.out_dir) if args.out_dir else root / cfg["out_dir"]

    episodes = [json.loads(l) for l in
                (args.manifest or root / cfg["manifest"]).read_text(encoding="utf-8").splitlines()
                if l.strip()]
    if args.limit:
        episodes = episodes[: args.limit]
    if args.num_shards > 1:
        episodes = episodes[args.shard::args.num_shards]
    if args.skip_done:
        episodes = [e for e in episodes
                    if not (out_root / f"{e['episode_id']}_c00" / "meta.json").is_file()]
    print(f"shard {args.shard}/{args.num_shards}: {len(episodes)} episodes to record", flush=True)

    ctx = RunContext.open(results_root=args.results_root,
                          subdir=cfg["results_subdir"] + (f"/shard{args.shard}" if args.num_shards > 1 else ""),
                          seed=seed, config=cfg, config_path=args.config, root=root,
                          extra={"out_dir": str(out_root),
                                 "episodes": [e["episode_id"] for e in episodes]})

    metas: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    runner = None
    current = None
    adapter = OracleAdapter(cfg)
    for ep in episodes:
        layout_dir = root / ep["layout_dir"]
        if layout_dir != current:
            if runner is not None:
                runner.close()
            runner = EpisodeRunner(cfg, layout_dir, seed=seed, want_video=False)
            current = layout_dir
        rec = ClipRecorder(runner, cfg)
        try:
            ep_metas = rec.record(ep, adapter, out_root)
        except RuntimeError as exc:   # e.g. G1 falls or stalls at the start: skip this route only
            failed.append({"episode_id": ep["episode_id"], "error": str(exc)})
            print(f"  {ep['episode_id']:<22} FAILED: {exc}", flush=True)
            continue
        metas.extend(ep_metas)
        print(f"  {ep['episode_id']:<22} {len(ep_metas):2d} clips  "
              f"{sum(m['frames'] for m in ep_metas):4d} frames "
              f"({sum(m['duration_s'] for m in ep_metas):5.1f}s)  "
              f"end={ep_metas[-1]['episode_termination']}", flush=True)
    if runner is not None:
        runner.close()
    if failed:
        ctx.write_json("failed_episodes.json", failed)
        print(f"{len(failed)} episode(s) produced no usable clip and were skipped", flush=True)

    g = cfg["gate"]
    need = [m for m in ("rgb", "depth", "segmentation", "edge")
            if cfg["modalities"].get(m)]
    checks = {
        "enough_clips": len(metas) >= int(g["min_clips"]),
        "frames_per_clip": all(m["frames"] >= int(g["min_frames_per_clip"])
                               for m in metas) and bool(metas),
        "all_modalities_present": all(
            all((out_root / m["clip_id"] /
                 ({"rgb": "rgb.mp4", "depth": "depth.mp4",
                   "segmentation": "segmentation.mp4", "edge": "edge.mp4"}[k])).is_file()
                for k in need) for m in metas) if g.get("require_all_modalities") else True,
        "pose_log_present": all((out_root / m["clip_id"] / "poses.npz").is_file()
                                for m in metas) if g.get("require_pose_log") else True,
        "depth_metres_written": all((out_root / m["clip_id"] / "depth_m.npy").is_file()
                                    for m in metas),
    }
    checks = {k: bool(v) for k, v in checks.items()}
    passed = all(checks.values())

    ctx.write_json("clips.json", {"gate_passed": passed, "checks": checks,
                                  "clips": metas})
    lines = ["# Stage 2 step 1 — raw clips", "", ctx.revision_line(),
             f"run: `{ctx.run_dir.name}`  seed: {seed}", f"output: `{out_root}`", "",
             "| clip | frames | duration | path | end |", "|---|---|---|---|---|"]
    for m in metas:
        lines.append(f"| {m['clip_id']} | {m['frames']} | {m['duration_s']:.1f} s | "
                     f"{m['trajectory_length_m']:.2f} m | {m['termination']} |")
    lines += ["", "| check | result |", "|---|---|"]
    for k, v in checks.items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
    ctx.write_text("report.md", "\n".join(lines) + "\n")

    print()
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"\nGATE: {'PASSED' if passed else 'FAILED'}")
    print(f"clips: {out_root}")
    print(f"results: {ctx.run_dir}")
    print(ctx.revision_line())
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
