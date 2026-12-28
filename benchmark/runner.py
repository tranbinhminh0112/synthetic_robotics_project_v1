"""Run one navigation episode: office scene, G1, camera, a VLN adapter.

Shared by the Step 1.7 smoke test and the Step 1.8 benchmark so the two cannot
drift apart. Metric definitions live in `score_episode`, in one place, and are
applied identically to every model and to the oracle.

What the policy may see
-----------------------
The adapter gets camera frames and the robot's own pose. It never gets the
layout, the goal or the A* route -- those stay in this module, which is also
where scoring happens. The oracle baseline is the one caller allowed to use
them, and it is implemented here rather than as an adapter so the separation is
structural rather than a promise.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "src"))

import mjlab  # noqa: F401,E402
import mjlab.tasks  # noqa: F401,E402
# Register this project's own tasks alongside mjlab's, so a config may name
# VlnG1-Velocity-Flat-Unitree-G1-Spin. Idempotent.
from g1_vln.stage1_benchmark.spin_task import register as _register_vln_tasks  # noqa: E402
_register_vln_tasks()
import mujoco  # noqa: E402
import torch  # noqa: E402
from mjlab.entity import EntityCfg  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg  # noqa: E402
from mjlab.utils.spec_config import CameraCfg  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402

from adapters.base import Observation, VelocityCommand  # noqa: E402

sys.path.insert(0, str(_REPO / "scripts"))
from dump_frames import camera_quat, fovy_from_cfg  # noqa: E402
from play_g1 import find_latest_checkpoint, neutralise_command_randomisation  # noqa: E402


@dataclass
class EpisodeResult:
    episode_id: str
    model: str
    seed: int
    success: bool = False
    spl: float = 0.0
    navigation_error_m: float = float("nan")
    collision_events: int = 0
    fell: bool = False
    steps: int = 0
    duration_s: float = 0.0
    path_length_m: float = 0.0
    optimal_length_m: float = float("nan")
    termination: str = ""              # stop | max_steps | fell | stuck | error
    stop_distance_m: float = float("nan")
    min_wall_clearance_m: float = float("inf")
    max_tilt_deg: float = 0.0
    latency: Dict[str, Any] = field(default_factory=dict)
    trajectory_xy: List[List[float]] = field(default_factory=list)
    video: Optional[str] = None
    instruction: str = ""
    error: Optional[str] = None


def _boxes_of(labels: Dict[str, Any]) -> List[Tuple[float, float, float, float]]:
    return [(b["center"][0], b["center"][1], b["half"][0], b["half"][1])
            for b in labels["boxes"]]


def clearance_to_boxes(boxes, x: float, y: float) -> float:
    """Distance from (x, y) to the nearest box face; 0 when inside one."""
    best = float("inf")
    for cx, cy, hx, hy in boxes:
        dx, dy = abs(x - cx) - hx, abs(y - cy) - hy
        if dx <= 0.0 and dy <= 0.0:
            return 0.0
        best = min(best, math.hypot(max(dx, 0.0), max(dy, 0.0)))
    return best


class EpisodeRunner:
    """Owns the simulator; one instance can run many episodes of one layout."""

    def __init__(self, cfg: Dict[str, Any], layout_dir: Path, seed: int = 0,
                 checkpoint: Optional[Path] = None, want_video: bool = True) -> None:
        self.cfg = cfg
        self.seed = seed
        self.layout_dir = layout_dir
        self.labels = json.loads((layout_dir / "labels.json").read_text(encoding="utf-8"))
        self.boxes = _boxes_of(self.labels)
        self.want_video = want_video

        configure_torch_backends()
        self.device = cfg.get("device", "cuda:0" if torch.cuda.is_available() else "cpu")
        task_id = cfg["task_id"]
        agent_cfg = load_rl_cfg(task_id)
        log_root = Path(cfg["log_root"])
        if not log_root.is_absolute():
            log_root = _REPO / log_root
        pinned = checkpoint or cfg.get("locomotion_checkpoint")
        if pinned:
            self.checkpoint = Path(pinned)
            if not self.checkpoint.is_absolute():
                self.checkpoint = _REPO / self.checkpoint
            if not self.checkpoint.is_file():
                raise FileNotFoundError(
                    f"pinned locomotion checkpoint not found: {self.checkpoint}")
        else:
            self.checkpoint = find_latest_checkpoint(log_root,
                                                     agent_cfg.experiment_name)

        cam = cfg["camera"]
        self.cam_cfg = cam
        fovy, fovx = fovy_from_cfg(cam)
        self.fovy_deg, self.fovx_deg = fovy, fovx

        env_cfg = load_env_cfg(task_id, play=True)
        env_cfg.scene.num_envs = 1
        env_cfg.seed = seed
        agent_cfg.seed = seed
        env_cfg.scene.entities["office"] = EntityCfg(
            spec_fn=lambda: mujoco.MjSpec.from_file(str(layout_dir / "office.xml")))

        cams = (CameraCfg(name=cam["name"], body=cam["mount_body"], mode="fixed",
                          fovy=fovy, pos=tuple(float(v) for v in cam["pos"]),
                          quat=camera_quat(float(cam["pitch_deg"]))),)
        self.look_down_name = None
        if cam.get("look_down"):
            ld = cam["look_down"]
            self.look_down_name = ld["name"]
            cams = cams + (CameraCfg(name=ld["name"], body=cam["mount_body"],
                                     mode="fixed", fovy=fovy,
                                     pos=tuple(float(v) for v in cam["pos"]),
                                     quat=camera_quat(float(ld["pitch_deg"]))),)
        robot_cfg = env_cfg.scene.entities["robot"]
        robot_cfg.cameras = tuple(robot_cfg.cameras) + cams

        sim_cfg = cfg.get("sim", {})
        if sim_cfg.get("njmax") is not None:
            env_cfg.sim.njmax = int(sim_cfg["njmax"])
        if sim_cfg.get("nconmax") is not None:
            env_cfg.sim.nconmax = int(sim_cfg["nconmax"])

        env_cfg.viewer.width = int(cam["width"])
        env_cfg.viewer.height = int(cam["height"])
        # The third-person camera for the video must be configured BEFORE the
        # env is built: OffscreenRenderer bakes an MjvCamera from this config in
        # its constructor, so mutating the config afterwards changes nothing and
        # the video comes out as the inside face of a corridor wall.
        for field_name, value in (cfg.get("video", {}).get("camera") or {}).items():
            setattr(env_cfg.viewer, field_name, float(value))
        env_cfg.viewer.max_extra_envs = 0
        twist_cfg = env_cfg.commands["twist"]
        assert isinstance(twist_cfg, UniformVelocityCommandCfg)
        neutralise_command_randomisation(twist_cfg)
        env_cfg.events.pop("randomize_terrain", None)
        self.env_cfg = env_cfg

        self.env = ManagerBasedRlEnv(cfg=env_cfg, device=self.device,
                                     render_mode="rgb_array")
        self.env.seed(seed)
        self.step_dt = self.env.step_dt
        self.wrapped = RslRlVecEnvWrapper(self.env, clip_actions=agent_cfg.clip_actions)
        runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
        runner = runner_cls(self.wrapped, asdict(agent_cfg), device=self.device)
        runner.load(str(self.checkpoint), load_cfg={"actor": True}, strict=True,
                    map_location=self.device)
        self.locomotion = runner.get_inference_policy(device=self.device)
        self.cmd_term = self.env.command_manager.get_term("twist")
        self.robot = self.env.scene["robot"]
        self.renderer = self.env._offline_renderer  # noqa: SLF001
        self.render_model = self.renderer._model  # noqa: SLF001

        def _cam_id(name: str) -> int:
            for cand in (f"robot/{name}", name):
                i = mujoco.mj_name2id(self.render_model, mujoco.mjtObj.mjOBJ_CAMERA, cand)
                if i >= 0:
                    return i
            raise RuntimeError(f"camera {name!r} not in compiled model")

        self.cam_name = f"robot/{cam['name']}"
        self.cam_id = _cam_id(cam["name"])
        self.look_down_cam = (f"robot/{self.look_down_name}"
                              if self.look_down_name else None)
        self.far_plane_m = float(self.render_model.vis.map.zfar
                                 * self.render_model.stat.extent)

        # Pinhole intrinsics implied by the camera config. InternNav builds its
        # own the same way (fx = fy = (width/2) / tan(hfov/2)), so a model that
        # projects a pixel goal onto the floor gets the geometry it expects.
        w, h = int(cam["width"]), int(cam["height"])
        fy = (h / 2.0) / math.tan(math.radians(fovy) / 2.0)
        self.intrinsics = np.array([[fy, 0.0, (w - 1) / 2.0],
                                    [0.0, fy, (h - 1) / 2.0],
                                    [0.0, 0.0, 1.0]], dtype=np.float64)

    # ------------------------------------------------------------------ render

    def _render(self, camera: str, with_depth: bool):
        self.renderer.update(self.env.sim.data, camera=camera)
        rgb = np.asarray(self.renderer.render()).copy()
        depth = None
        if with_depth:
            self.renderer.renderer.enable_depth_rendering()
            try:
                self.renderer.update(self.env.sim.data, camera=camera)
                d = np.asarray(self.renderer.render()).astype(np.float32).copy()
            finally:
                self.renderer.renderer.disable_depth_rendering()
            # No-return becomes NaN; adapters decide what their model wants.
            d[d >= self.far_plane_m * 0.999] = np.nan
            depth = d
        return rgb, depth

    # ----------------------------------------------------------------- episode

    def run(self, episode: Dict[str, Any], adapter, max_steps: int,
            stuck_window: int, stuck_min_progress_m: float,
            collision_clearance_m: float, success_radius_m: float,
            video_path: Optional[Path] = None, video_every: int = 4,
            third_person: Optional[Dict[str, Any]] = None,
            stuck_min_rotation_rad: float = 0.0) -> EpisodeResult:
        start = episode["start"]
        goal_xy = tuple(episode["goal"]["position_xy"])
        # SPL's l is the geodesic (any-angle, collision-clearance inflation).
        # Older manifests only carry the 8-connected A* length, which
        # overstated l by 4-10 % and let SPL saturate at 1 (NOTES P-1.11-c).
        ref = episode["reference_path"]
        optimal = float(ref.get("geodesic_length_m", ref["optimal_length_m"]))
        instruction = episode["instruction"]

        # The event manager holds its own copy of the term config, so the start
        # pose has to be written through `get_term_cfg` on the LIVE manager.
        # Writing it on `env_cfg` after the env exists silently does nothing and
        # every episode starts at the origin instead.
        self.env.event_manager.get_term_cfg("reset_base").params["pose_range"] = {
            "x": (float(start["position_xy"][0]), float(start["position_xy"][0])),
            "y": (float(start["position_xy"][1]), float(start["position_xy"][1])),
            "z": (0.0, 0.0),
            "yaw": (float(start["yaw_rad"]), float(start["yaw_rad"])),
        }
        res = EpisodeResult(episode_id=episode["episode_id"], model=adapter.name,
                            seed=self.seed, optimal_length_m=optimal,
                            instruction=instruction)

        obs_t, _ = self.wrapped.reset()

        # Confirm the reset actually placed the robot where the episode says.
        spawn = self.robot.data.root_link_pos_w[0]
        spawn_xy = (float(spawn[0]), float(spawn[1]))
        spawn_err = math.dist(spawn_xy, tuple(start["position_xy"]))
        if spawn_err > 0.25:
            raise RuntimeError(
                f"{episode['episode_id']}: robot spawned at {spawn_xy} but the "
                f"episode starts at {tuple(start['position_xy'])} "
                f"({spawn_err:.2f} m off). The reset event did not take effect.")

        adapter.reset(instruction)

        frames: List[np.ndarray] = []
        traj: List[Tuple[float, float]] = []
        # Cumulative |yaw change|, so turning left then right (or a full
        # circle) still counts as rotation. A net difference called a robot
        # that turned 60 deg each way "stuck" (NOTES P-1.11-g).
        yaw_travel: List[float] = []
        in_contact = False
        termination = "max_steps"
        del third_person  # applied once in __init__, before the renderer exists
        want_video = self.want_video and video_path is not None

        for step in range(max_steps):
            pos = self.robot.data.root_link_pos_w[0]
            x, y = float(pos[0]), float(pos[1])
            yaw = float(self.robot.data.heading_w[0])
            traj.append((x, y))
            # Accumulated every 10 steps (0.2 s): per-step gait sway would
            # otherwise add up to a "rotation" on a robot standing still.
            if not yaw_travel:
                yaw_travel.append(0.0)
                prev_yaw = yaw
            elif step % 10 == 0:
                d = yaw - prev_yaw
                yaw_travel.append(yaw_travel[-1] + abs(math.atan2(math.sin(d), math.cos(d))))
                prev_yaw = yaw
            else:
                yaw_travel.append(yaw_travel[-1])

            clear = clearance_to_boxes(self.boxes, x, y)
            res.min_wall_clearance_m = min(res.min_wall_clearance_m, clear)
            if clear <= collision_clearance_m:
                if not in_contact:
                    res.collision_events += 1
                    in_contact = True
            else:
                in_contact = False

            looking = adapter.wants_frame(step)
            rgb = depth = None
            extra: Dict[str, Any] = {"intrinsics": self.intrinsics.tolist()}
            cam_pos = np.zeros(3)
            if looking:
                rgb, depth = self._render(self.cam_name,
                                          with_depth=adapter.needs_depth)
                if adapter.needs_look_down and self.look_down_cam:
                    ld_rgb, ld_depth = self._render(self.look_down_cam,
                                                    with_depth=True)
                    from adapters import protocol as _p
                    extra["look_down_rgb"] = _p.encode_array(ld_rgb)
                    extra["look_down_depth"] = _p.encode_array(ld_depth)
                cam_pos = np.array(self.renderer._data.cam_xpos[self.cam_id])  # noqa: SLF001

            observation = Observation(
                rgb=rgb, depth=depth, step_index=step, t_s=step * self.step_dt,
                position_xy=(x, y), yaw_rad=yaw,
                camera_height_m=float(cam_pos[2]),
                camera_pitch_rad=math.radians(float(self.cam_cfg["pitch_deg"])),
                speed_mps=float(self.robot.data.root_link_lin_vel_b[0][0]))
            observation.__dict__["extra"] = extra

            try:
                cmd: VelocityCommand = adapter.step(observation)
            except Exception as exc:
                res.error = repr(exc)
                termination = "error"
                break

            if cmd.stop:
                termination = "stop"
                break

            self.cmd_term.vel_command_b[:, 0] = cmd.vx
            self.cmd_term.vel_command_b[:, 1] = cmd.vy
            self.cmd_term.vel_command_b[:, 2] = cmd.yaw_rate

            with torch.inference_mode():
                action = self.locomotion(obs_t)
            obs_t, _rew, dones, _extras = self.wrapped.step(action)

            g = self.robot.data.projected_gravity_b[0]
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))
            res.max_tilt_deg = max(res.max_tilt_deg, tilt)

            if want_video and step % video_every == 0:
                frame = self.env.render()
                if frame is not None:
                    frames.append(np.asarray(frame))

            if int(dones[0]) != 0:
                fired = [n for n in self.env.termination_manager.active_terms
                         if bool(self.env.termination_manager.get_term(n)[0])]
                if "fell_over" in fired:
                    res.fell = True
                    termination = "fell"
                else:
                    termination = ",".join(fired) or "terminated"
                break

            if step >= stuck_window:
                moved = math.dist(traj[-stuck_window], (x, y))
                # Turning on the spot IS progress. Once the walking policy could
                # rotate without translating, a translation-only test started
                # calling a legitimate turn "stuck" -- InternVLA episodes all
                # ended at exactly stuck_window + 1 steps.
                turned = yaw_travel[-1] - yaw_travel[-stuck_window]
                if moved < stuck_min_progress_m and turned < stuck_min_rotation_rad:
                    termination = "stuck"
                    break

        pos = self.robot.data.root_link_pos_w[0]
        final = (float(pos[0]), float(pos[1]))
        traj.append(final)
        res.steps = len(traj) - 1
        res.duration_s = res.steps * self.step_dt
        res.trajectory_xy = [[round(a, 4), round(b, 4)] for a, b in traj]
        res.path_length_m = float(sum(math.dist(a, b) for a, b in zip(traj, traj[1:])))
        res.termination = termination
        res.navigation_error_m = math.dist(final, goal_xy)
        res.stop_distance_m = res.navigation_error_m
        res.latency = adapter.timing()

        # Success requires the model to have CALLED the stop, not merely to have
        # ended up near the goal: a robot that runs out of steps on top of the
        # target has not completed the instruction.
        res.success = bool(termination == "stop"
                           and res.navigation_error_m <= success_radius_m)
        res.spl = (optimal / max(res.path_length_m, optimal, 1e-6)
                   if res.success else 0.0)

        if want_video and frames:
            import mediapy
            video_path.parent.mkdir(parents=True, exist_ok=True)
            mediapy.write_video(str(video_path), frames,
                                fps=max(1, round(1.0 / self.step_dt / video_every)))
            res.video = str(video_path)
        return res

    def close(self) -> None:
        self.wrapped.close()
