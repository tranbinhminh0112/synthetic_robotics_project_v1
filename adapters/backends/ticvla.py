"""TIC-VLA behind the policy server. Runs in the miniforge `tic-vla` env.

The model emits a reasoning block plus waypoints. `predict` takes image *paths*,
so each frame is written to a scratch file first.

Everything below follows upstream's own closed-loop legged-robot driver,
`DynaNav/behavior/spot_test_ticvla.py`, rather than the single-frame sample
script the first version was built from (NOTES P-1.11-a):

* the robot is driven by the ACTION-EXPERT tensor (30 x (dx, dy), body frame,
  0.1 s apart), followed with a lookahead -- not by the text <answer> points;
* up to four frames are passed, 3 s apart: -9 s, -6 s, -3 s, now (l. 1317);
* `previous_waypoints_text` is the robot's MEASURED displacement over each past
  second, in the body frame at the start of that second (l. 820-840, 1369);
* `robot_type` is "legged robot" (l. 1053);
* robot_state is (vx, vy, vz, yaw_speed, dx, dy) with dx, dy the displacement
  since generation started -- zero here, because generation is synchronous.
"""

from __future__ import annotations

import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

from adapters import protocol  # noqa: E402


def _abs(cfg, key, default):
    """Resolve a config path against the repo root.

    Both of these backends chdir into their upstream repo, so any relative path
    kept in sys.path or used later would silently point somewhere else after
    the chdir.
    """
    value = cfg.get(key) or default
    p = Path(value)
    return p if p.is_absolute() else Path(cfg["repo_root"]) / p


class Backend:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        dynanav = _abs(cfg, "repo_dir", "third_party/stage1/TIC-VLA")
        sub = cfg.get("package_subdir")
        if sub:
            dynanav = dynanav / sub
        sys.path.insert(0, str(dynanav))
        os.chdir(dynanav)

        import torch
        from ticvla import TICVLA

        self.torch = torch
        base = _abs(cfg, "base_model", "data/raw/stage1/internvl3_1b")
        ckpt = _abs(cfg, "checkpoint",
                    "data/raw/stage1/tic_vla_release/TIC-VLA-model.ckpt")
        self.model = TICVLA(model_path=str(base), device=cfg.get("device", "cuda:0"))
        state = torch.load(ckpt, map_location="cpu")["state_dict"]
        state = {k[len("model."):]: v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

        self.robot_type = cfg.get("robot_type", "wheeled robot")
        self.replan_every = int(cfg.get("replan_every", 4))
        self.max_waypoints = int(cfg.get("max_waypoints", 30))
        self.control_dt = float(cfg.get("control_dt", 0.02))
        self._tmp = Path(tempfile.mkdtemp(prefix="ticvla_frames_"))
        self.instruction = ""
        self._last_run = -10 ** 9
        self._prev_text = ""
        self.stop_radius_m = float(cfg.get("stop_radius_m", 0.25))
        self.stop_confirmations = int(cfg.get("stop_confirmations", 3))
        self._still_replans = 0
        self._sentinels = 0
        self.sentinel_confirmations = int(cfg.get("sentinel_confirmations", 2))
        self.sentinel_expert_reach_m = float(cfg.get("sentinel_expert_reach_m", 0.30))
        self.history_period_s = float(cfg.get("history_period_s", 1.0))
        self.image_spacing_s = float(cfg.get("image_spacing_s", 3.0))
        self.num_images = int(cfg.get("num_images", 4))
        self._frames = []        # (t_s, path)
        self._poses = []         # (t_s, x, y, yaw) sampled every history_period_s
        self._last_pose = None   # (t_s, yaw) for the yaw-rate estimate

    def describe(self) -> Dict[str, Any]:
        return {"model": "tic_vla", "robot_type": self.robot_type,
                "replan_every": self.replan_every,
                "max_waypoints": self.max_waypoints,
                "plan_source": "action-expert waypoints[0] (body frame, metres); stop from text 9 s plan",
                "stop_radius_m": self.stop_radius_m,
                "stop_confirmations": self.stop_confirmations}

    def reset(self, instruction: str, seed: int = 0) -> None:
        self.instruction = instruction
        self.torch.manual_seed(seed)
        self._last_run = -10 ** 9
        self._still_replans = 0
        self._sentinels = 0
        self._frames = []
        self._poses = []
        self._last_pose = None

    # ------------------------------------------------------------- history

    def _record_pose(self, t_s: float, x: float, y: float, yaw: float) -> None:
        if not self._poses or t_s - self._poses[-1][0] >= self.history_period_s - 1e-6:
            self._poses.append((t_s, x, y, yaw))

    def _previous_waypoints_text(self, t_s: float) -> str:
        """Upstream's training format: per-second displacement, body frame of
        the start of that second (spot_test_ticvla.py l. 820-840 and 1369)."""
        pts = []
        for (_, x0, y0, yaw0), (_, x1, y1, _) in zip(self._poses, self._poses[1:]):
            dx, dy = x1 - x0, y1 - y0
            c, s = math.cos(yaw0), math.sin(yaw0)
            fx, fy = c * dx + s * dy, -s * dx + c * dy
            # Upstream skips exact-zero offsets (its initial placeholder).
            if abs(fx) < 1e-6 and abs(fy) < 1e-6:
                continue
            pts.append(f"({fx:.2f}, {fy:.2f}, {0.0:.2f})")
        if not pts:
            return (f"From 0.0s to current timestamp time is {t_s:.1f}s. "
                    f"No waypoints available.")
        return (f"From 0.0s to current timestamp time is {t_s:.1f}s. "
                f"(a list of waypoints 1s in between): {', '.join(pts)}\n"
                f"Each waypoint (x, y, z) is the displacement over the previous "
                f"1.0s. x is forward, y is left, z is up.")

    def _sampled_frames(self):
        """Newest frame plus up to three more 3 s apart, oldest first."""
        if not self._frames:
            return []
        t_now = self._frames[-1][0]
        picked = []
        for k in range(self.num_images - 1, -1, -1):
            want = t_now - k * self.image_spacing_s
            if k and want < self._frames[0][0] - 1e-6:
                continue
            best = min(self._frames, key=lambda f: abs(f[0] - want))
            if best[1] not in picked:
                picked.append(best[1])
        return picked

    # ---------------------------------------------------------------- step

    def step(self, rgb, depth, position_xy, yaw_rad, step_index, extra=None):
        del depth
        extra = extra or {}
        t_s = step_index * self.control_dt
        self._record_pose(t_s, float(position_xy[0]), float(position_xy[1]),
                          float(yaw_rad))
        if (step_index - self._last_run) < self.replan_every:
            return protocol.make_response(protocol.KIND_IDLE, model_ran=False)

        from PIL import Image
        path = self._tmp / f"frame_{step_index:06d}.png"
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(path)
        self._frames.append((t_s, str(path)))
        # 9 s of history is all that is ever sampled.
        horizon = (self.num_images - 1) * self.image_spacing_s + 2.0
        self._frames = [f for f in self._frames if t_s - f[0] <= horizon]

        # robot_state = [vx, vy, vz, yaw_speed, dx, dy]
        state = self.torch.zeros(6)
        v = extra.get("robot_velocity")
        if v:
            state[0], state[1] = float(v[0]), float(v[1])
        if self._last_pose is not None and t_s > self._last_pose[0]:
            d = float(yaw_rad) - self._last_pose[1]
            state[3] = math.atan2(math.sin(d), math.cos(d)) / (t_s - self._last_pose[0])
        self._last_pose = (t_s, float(yaw_rad))

        prev_text = self._previous_waypoints_text(t_s)
        images = self._sampled_frames()
        t0 = time.perf_counter()
        with self.torch.inference_mode():
            response, waypoints, _, _kv, _ = self.model.predict(
                image_paths=images, instruction=self.instruction,
                robot_state=state, current_step=step_index,
                time_delay=float(extra.get("time_delay_s", 0.0)),
                previous_waypoints_text=prev_text,
                robot_type=self.robot_type)
        latency = time.perf_counter() - t0
        self._last_run = step_index

        # Upstream drives with waypoints[0] as a (T, 2) polyline in metres,
        # body frame (spot_test_ticvla.py l. 1435-1450).
        expert = np.asarray(waypoints[0].float().cpu()).reshape(-1, 2)[: self.max_waypoints]
        text_pts = [(float(a), float(b)) for a, b, _c in
                    re.findall(r"\(\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,"
                               r"\s*(-?\d+\.?\d*)\s*\)", response or "")]
        pts = [(0.0, 0.0)] + [tuple(map(float, p)) for p in expert.tolist()]

        # The model has no STOP token. Stop when the VLM's own 9 s plan (the
        # text) goes nowhere, sustained. The expert is not used for this: it is
        # a 3 s horizon conditioned on current speed, so it is short for a robot
        # that is merely starting up.
        #
        # The VLM was trained to answer (-100, -100, -100) x 3 whenever fewer
        # than 9 s of trajectory remained (ticvla/data/vlm_data.py l. 519-528:
        # guidance_waypoint defaults to -100 unless len(future) > 89), i.e. near
        # the end of the route. Upstream's RL env treats it as "no guidance"
        # (rl/env/env.py l. 1308). Read as "arrived" here; measured on a TRAIN
        # episode it first appeared 2.1 m from the goal (NOTES P-1.11-b). The
        # first adapter parsed it as a 141 m plan and never stopped.
        sentinel = bool(text_pts) and all(abs(x) >= 99.0 and abs(y) >= 99.0
                                          for x, y in text_pts)
        if sentinel:
            text_pts = []
        reach_text = max((math.hypot(x, y) for x, y in text_pts), default=None)
        reach_expert = float(np.max(np.hypot(expert[:, 0], expert[:, 1]))) if expert.size else 0.0
        reach = reach_text if reach_text is not None else reach_expert
        self._still_replans = (self._still_replans + 1
                               if (not sentinel and reach < self.stop_radius_m) else 0)
        # The sentinel means "under 9 s of route left" for a robot trained at
        # 1-1.5 m/s -- several metres out for the G1 -- so on its own it is not
        # arrival. Upstream keeps driving on the expert while it is up. Stop only
        # when the expert, too, has stopped going anywhere.
        arrived = sentinel and reach_expert < self.sentinel_expert_reach_m
        self._sentinels = self._sentinels + 1 if arrived else 0
        stop = (self._sentinels >= self.sentinel_confirmations
                or self._still_replans >= self.stop_confirmations)

        print(f"[ticvla-adapter] step={step_index} imgs={len(images)} "
              f"text={[tuple(round(v, 2) for v in q) for q in text_pts[:3]]} "
              f"expert_end={tuple(round(float(v), 2) for v in expert[-1])} "
              f"expert_reach={reach_expert:.2f} still={self._still_replans} sentinel={self._sentinels} stop={stop}",
              flush=True)
        return protocol.make_response(
            protocol.KIND_TRAJECTORY, points_body=pts, stop=stop,
            model_ran=True, latency_s=latency, raw_text=response or "",
            info={"num_text_waypoints": len(text_pts),
                  "num_expert_waypoints": int(expert.shape[0]),
                  "num_images": len(images),
                  "plan_reach_m": reach,
                  "text_reach_m": reach_text,
                  "expert_reach_m": reach_expert,
                  "still_replans": self._still_replans,
                  "sentinels": self._sentinels,
                  "text_points": text_pts[:3],
                  "previous_waypoints_text": prev_text[-300:]})
