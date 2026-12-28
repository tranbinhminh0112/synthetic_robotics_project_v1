"""InternVLA-N1 DualVLN behind the policy server. Runs in stage1/envs/internnav-vln.

Reuses `InternVLAN1DualSystem` from Phase 1 unchanged, which in turn calls
upstream's own step_s2 / step_s1 / traj_to_actions. See docs/internvla_io.md.

The model has three output shapes and this backend maps them onto two wire
kinds: a discrete action sequence, or a trajectory in the body frame. The
look-down request is handled here rather than being passed on, because it is a
camera command, not a motion command.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

from adapters import protocol  # noqa: E402


class Backend:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        from g1_vln.stage1_benchmark.internvla_n1 import InternVLAN1DualSystem

        model_dir = cfg.get("model_path")
        kwargs = {"attention": cfg.get("attention", "flash_attention_2"),
                  "device": cfg.get("device", "cuda:0")}
        if model_dir:
            md = Path(model_dir)
            kwargs["model_dir"] = md if md.is_absolute() else Path(cfg["repo_root"]) / md
        self.policy = InternVLAN1DualSystem(**kwargs)
        self.depth_clip_m = float(cfg.get("depth_clip_m", 5.0))
        # docs/internvla_io.md section 4: S2 is not meant to run every step, and
        # upstream ships no default for the gap, so it is a config value here.
        self.plan_step_gap = int(cfg.get("plan_step_gap", 4))
        self.look_down_deg = float(cfg.get("look_down_deg", 30.0))
        self._step = 0
        self._last_s2 = -10 ** 9
        self._look_down_missing = 0
        self._episode = 0
        self._debug_root = Path(
            cfg.get("debug_root") or tempfile.mkdtemp(prefix="internvla_debug_"))

    def describe(self) -> Dict[str, Any]:
        return {"model": "internvla_n1_dualvln",
                "plan_step_gap": self.plan_step_gap,
                "depth_clip_m": self.depth_clip_m,
                "look_down_deg": self.look_down_deg}

    def reset(self, instruction: str, seed: int = 0) -> None:
        self.instruction = instruction
        self._step = 0
        self._last_s2 = -10 ** 9
        del seed  # the wrapper seeds nothing; S2 is greedy and S1 samples
        # Upstream's step_s2 writes a debug JPEG into save_dir on every call, and
        # the wrapper's reset() deletes the directory it just made. Give it a
        # scratch directory of our own instead of letting the save fail.
        self._episode += 1
        debug_dir = self._debug_root / f"episode_{self._episode:04d}"
        self.policy.reset(debug_dir=debug_dir)

    def _clean_depth(self, depth: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Metres in, metres out. No-return pixels become the clip distance.

        docs/internvla_io.md P-1.5-b: nothing in upstream checks depth units, so
        the conversion is done once, here, and never again.
        """
        if depth is None:
            return None
        d = np.asarray(depth, dtype=np.float32).copy()
        d[~np.isfinite(d)] = self.depth_clip_m
        np.clip(d, 0.0, self.depth_clip_m, out=d)
        return d

    def step(self, rgb, depth, position_xy, yaw_rad, step_index, extra=None):
        extra = extra or {}
        run = (step_index - self._last_s2) >= self.plan_step_gap
        if not run:
            self._step = step_index
            return protocol.make_response(protocol.KIND_IDLE, model_ran=False)

        look_down_rgb = protocol.decode_array(extra.get("look_down_rgb"))
        look_down_depth = protocol.decode_array(extra.get("look_down_depth"))
        if extra.get("intrinsics") is None:
            raise ValueError("InternVLA-N1 needs camera intrinsics; none were sent")
        K = np.asarray(extra["intrinsics"], dtype=np.float64)

        forward_frame = (np.asarray(rgb), self._clean_depth(depth))
        if look_down_rgb is None:
            # decide() only calls this when S2 asks to look down, so falling back
            # to the forward frame keeps the call total rather than crashing --
            # but it means the pixel goal is read off the wrong view, so say so.
            def look_down():
                self._look_down_missing += 1
                return forward_frame
        else:
            ld = (np.asarray(look_down_rgb), self._clean_depth(look_down_depth))

            def look_down():
                return ld

        t0 = time.perf_counter()
        decision = self.policy.decide(
            instruction=self.instruction, forward=forward_frame,
            look_down=look_down, K=K)
        latency = time.perf_counter() - t0
        self._last_s2 = step_index

        if decision.outcome == "pixel_goal" and decision.trajectory is not None:
            return protocol.make_response(
                protocol.KIND_TRAJECTORY,
                points_body=np.asarray(decision.trajectory).tolist(),
                model_ran=True, latency_s=latency,
                raw_text=decision.s2_calls[0].text if decision.s2_calls else "",
                info={"pixel_goal_uv": list(decision.pixel_goal_uv or []),
                      "goal_view": decision.goal_view,
                      "look_down_missing": self._look_down_missing,
                      "num_samples": (len(decision.trajectory_samples)
                                      if decision.trajectory_samples is not None else 0)})

        actions = list(decision.actions or [])
        return protocol.make_response(
            protocol.KIND_DISCRETE, actions=actions,
            stop=(protocol_stop := 0 in actions), model_ran=True, latency_s=latency,
            raw_text=decision.s2_calls[0].text if decision.s2_calls else "",
            info={"outcome": decision.outcome, "stop_in_sequence": protocol_stop})
