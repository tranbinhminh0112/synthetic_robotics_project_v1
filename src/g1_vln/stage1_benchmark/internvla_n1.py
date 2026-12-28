"""InternVLA-N1 DualVLN policy wrapper (runs in the internnav-vln env).

``InternVLAN1DualSystem.decide`` makes one navigation decision the way InternNav's
Habitat evaluator does (third_party/stage1/InternNav/internnav/habitat_extensions/
vln/habitat_vln_evaluator.py):

1. S2 (Qwen2.5-VL) on the forward frame, resized to 384x384.
2. If S2 answers ``↓`` (look down), S2 continues the same conversation with the
   look-down frame at full resolution. A numeric answer ``"a b"`` is a pixel goal
   at column ``a``, row ``b`` of that frame (verified in Phase 1, see stage1/PHASE1.md).
3. The pixel goal's latent conditions S1 (diffusion policy) on that frame:
   RGB 224x224 in [0, 1], depth 224x224 NEAREST in meters, clipped to 5 m.
   S1 returns several sampled trajectories; their mean is the plan.

Any other S2 answer (``←``, ``→``, ``↑``, ``STOP``) is returned as discrete actions.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
INTERNNAV = ROOT / "third_party/stage1/InternNav"
DEFAULT_MODEL = ROOT / "data/raw/stage1/internvla_n1_dualvln"

STOP, FORWARD, LEFT, RIGHT, LOOK_DOWN = 0, 1, 2, 3, 5
ACTION_NAMES = {STOP: "STOP", FORWARD: "FORWARD", LEFT: "LEFT", RIGHT: "RIGHT", LOOK_DOWN: "LOOK_DOWN"}
S1_IMAGE_SIZE = 224
S1_DEPTH_CLIP_M = 5.0  # sys1_depth_threshold in the InternNav evaluator/agent
S2_RESIZE = 384

Frame = tuple  # (rgb uint8 HxWx3, depth float32 HxW in meters)


@dataclass
class S2Call:
    view: str            # "forward" or "look_down"
    text: str            # raw S2 answer
    actions: Optional[list]
    latency_s: float


@dataclass
class Decision:
    outcome: str                                   # "pixel_goal" | "discrete" | "stop"
    s2_calls: list = field(default_factory=list)
    actions: Optional[list] = None                 # discrete actions when outcome != pixel_goal
    goal_view: Optional[str] = None                # frame the pixel goal refers to
    pixel_goal_uv: Optional[tuple] = None          # (column, row) in that frame
    trajectory: Optional[np.ndarray] = None        # (T+1, 2) mean plan, body frame (x fwd, y left), m
    trajectory_samples: Optional[np.ndarray] = None  # (B, T+1, 2) individual S1 samples
    trajectory_as_actions: Optional[list] = None   # InternNav's discretisation of the plan
    s1_latency_s: Optional[float] = None


def action_names(actions) -> list:
    return [ACTION_NAMES.get(int(a), str(a)) for a in actions]


class InternVLAN1DualSystem:
    def __init__(self, model_dir: Path = DEFAULT_MODEL, device: str = "cuda:0",
                 attention: str = "flash_attention_2", debug_root: Optional[Path] = None):
        # InternNav resolves some assets relative to its repo root, so it must be the cwd.
        sys.path.insert(0, str(INTERNNAV))
        os.chdir(INTERNNAV)
        os.environ["INTERNNAV_ATTN_IMPLEMENTATION"] = attention
        if debug_root is not None:
            os.environ["INTERNNAV_OUTPUT_DIR"] = str(debug_root)

        import torch
        from internnav.agent.internvla_n1_agent_realworld import InternVLAN1AsyncAgent
        from internnav.model.utils.vln_utils import traj_to_actions

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self._torch = torch
        self._traj_to_actions = traj_to_actions
        self.device = device

        class AgentArgs:
            pass
        AgentArgs.device = device
        AgentArgs.model_path = str(Path(model_dir).resolve())
        AgentArgs.resize_w = AgentArgs.resize_h = S2_RESIZE
        AgentArgs.num_history = 8
        AgentArgs.plan_step_gap = 4
        self.agent = InternVLAN1AsyncAgent(AgentArgs)

    # ------------------------------------------------------------------ episode API
    def reset(self, debug_dir: Optional[Path] = None) -> None:
        self.agent.reset()
        # reset() always creates an empty test_data/<timestamp> dir inside InternNav; drop it.
        try:
            os.rmdir(self.agent.save_dir)
        except OSError:
            pass
        if debug_dir is not None:
            self.agent.save_dir = str(debug_dir)
            os.makedirs(debug_dir, exist_ok=True)

    def decide(self, instruction: str, forward: Frame, look_down: Callable[[], Frame], K: np.ndarray) -> Decision:
        """One S2 (+ optional look-down S2) + S1 decision. ``look_down`` is only called if S2 asks for it."""
        decision = Decision(outcome="discrete")
        actions, latent, pixel = self._s2(decision, instruction, forward, K, view="forward")
        goal_frame = forward
        if actions and actions[0] == LOOK_DOWN:
            goal_frame = look_down()
            actions, latent, pixel = self._s2(decision, instruction, goal_frame, K, view="look_down")

        if latent is None:
            decision.actions = list(actions or [])
            decision.outcome = "stop" if decision.actions[:1] == [STOP] else "discrete"
            return decision

        decision.outcome = "pixel_goal"
        decision.goal_view = decision.s2_calls[-1].view
        decision.pixel_goal_uv = (int(pixel[1]), int(pixel[0]))  # agent stores [row, col]
        self._s1(decision, latent, goal_frame)
        return decision

    # ------------------------------------------------------------------ internals
    def _s2(self, decision, instruction, frame, K, view):
        torch = self._torch
        K4 = np.eye(4)
        K4[:3, :3] = K
        rgb, depth = frame
        t0 = time.monotonic()
        with torch.inference_mode():
            actions, latent, pixel = self.agent.step_s2(
                rgb, depth, np.eye(4), instruction, K4, look_down=(view == "look_down"))
        torch.cuda.synchronize()
        decision.s2_calls.append(S2Call(
            view=view,
            text=self.agent.llm_output,
            actions=[int(a) for a in actions] if actions is not None else None,
            latency_s=time.monotonic() - t0,
        ))
        return actions, latent, pixel

    def _s1(self, decision, latent, frame):
        torch = self._torch
        rgb, depth = frame
        img = torch.tensor(np.array(Image.fromarray(rgb).resize((S1_IMAGE_SIZE, S1_IMAGE_SIZE))))
        img = img.to(torch.bfloat16) / 255
        d = np.array(Image.fromarray(depth).resize((S1_IMAGE_SIZE, S1_IMAGE_SIZE), Image.NEAREST), dtype=np.float32)
        d = torch.as_tensor(np.minimum(d, S1_DEPTH_CLIP_M)).unsqueeze(-1).to(torch.bfloat16)
        # At the decision step the pixel-goal frame and the current frame are the same image.
        rgbs = torch.stack([img, img.clone()]).unsqueeze(0).to(self.device)
        depths = torch.stack([d, d.clone()]).unsqueeze(0).to(self.device)

        t0 = time.monotonic()
        with torch.inference_mode():
            dp_actions = self.agent.step_s1(latent, rgbs, depths)
        torch.cuda.synchronize()
        decision.s1_latency_s = time.monotonic() - t0

        # traj_to_actions rescales its input in place, so each call gets its own copy.
        decision.trajectory = np.asarray(self._traj_to_actions(dp_actions.clone(), use_discrate_action=False))
        decision.trajectory_as_actions = list(self._traj_to_actions(dp_actions.clone(), use_discrate_action=True))
        deltas = dp_actions.clone().float().cpu().numpy()[:, :, :2] / 4.0  # same unnormalisation
        cum = np.cumsum(deltas, axis=1)
        decision.trajectory_samples = np.concatenate([np.zeros_like(cum[:, :1]), cum], axis=1)
