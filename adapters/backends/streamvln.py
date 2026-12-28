"""StreamVLN behind the policy server. Runs in stage1/envs/streamvln-blackwell.

See docs/streamvln_io.md. RGB only: upstream fakes depth and pose itself and
says so in a comment, so this backend does not send them either.
"""

from __future__ import annotations

import os
import sys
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
        streamvln_dir = _abs(cfg, "repo_dir", "third_party/stage1/StreamVLN")
        sys.path.insert(0, str(streamvln_dir / "streamvln"))
        sys.path.insert(0, str(streamvln_dir))
        os.chdir(streamvln_dir)

        import torch
        import transformers
        from model.stream_video_vln import StreamVLNForCausalLM
        from streamvln_agent import VLNEvaluator

        self.torch = torch
        model_dir = _abs(cfg, "model_path", "data/raw/stage1/streamvln")
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(model_dir), model_max_length=int(cfg.get("model_max_length", 4096)),
            padding_side="right")
        config = transformers.AutoConfig.from_pretrained(str(model_dir))
        # The released shards carry the full SigLIP tower, so build it locally
        # rather than fetching google/siglip-* from the Hub.
        config.streamvln_vision_in_checkpoint = True
        model = StreamVLNForCausalLM.from_pretrained(
            str(model_dir), attn_implementation=cfg.get("attention", "flash_attention_2"),
            torch_dtype=torch.bfloat16, config=config, low_cpu_mem_usage=False)

        self.num_frames = int(cfg.get("num_frames", 32))
        self.num_history = int(cfg.get("num_history", 8))
        self.num_future_steps = int(cfg.get("num_future_steps", 4))
        model.model.num_history = self.num_history
        model.reset(1)
        model.requires_grad_(False)
        model.to(cfg.get("device", "cuda:0"))
        model.eval()

        class AgentArgs:
            num_frames = self.num_frames
            num_history = self.num_history
            num_future_steps = self.num_future_steps

        # Intrinsics are stacked into the input tensor but the model does not
        # use voxel pooling in this release; upstream's own values are kept so
        # nothing differs from the reference path.
        sensors = {"rgb_height": 1.25,
                   "camera_intrinsic": np.array([[192.0, 0.0, 191.42857143, 0.0],
                                                 [0.0, 192.0, 191.42857143, 0.0],
                                                 [0.0, 0.0, 1.0, 0.0],
                                                 [0.0, 0.0, 0.0, 1.0]])}
        self.agent = VLNEvaluator(sensors, model=model, tokenizer=tokenizer, args=AgentArgs)
        self.instruction = ""

    def describe(self) -> Dict[str, Any]:
        return {"model": "streamvln", "num_frames": self.num_frames,
                "num_history": self.num_history,
                "num_future_steps": self.num_future_steps,
                "attention": self.cfg.get("attention", "flash_attention_2"),
                "uses_depth": False}

    def reset(self, instruction: str, seed: int = 0) -> None:
        self.instruction = instruction
        self.torch.manual_seed(seed)
        self.agent.reset_memory()
        self.agent.step_id = 0

    def step(self, rgb, depth, position_xy, yaw_rad, step_index, extra=None):
        del depth, position_xy, yaw_rad, extra  # RGB-only model
        # docs/streamvln_io.md 2.4: the network runs once every
        # num_future_steps; the other steps only push a frame into the buffer,
        # and step_id must be advanced by the caller or memory never resets.
        run = (self.agent.step_id % self.num_future_steps) == 0
        t0 = time.perf_counter()
        with self.torch.inference_mode():
            actions, _generate_s, llm_text = self.agent.step(
                0, np.asarray(rgb, dtype=np.uint8), self.instruction, run_model=run)
        latency = time.perf_counter() - t0
        self.agent.step_id += 1

        if actions is None:
            return protocol.make_response(protocol.KIND_IDLE, model_ran=False,
                                          latency_s=latency)
        actions = list(actions)
        return protocol.make_response(
            protocol.KIND_DISCRETE, actions=actions, stop=(0 in actions),
            model_ran=True, latency_s=latency, raw_text=llm_text or "",
            # An unparseable generation also yields [0]; the two are different
            # events and Step 1.9 must be able to tell them apart.
            info={"stop_is_explicit": bool(llm_text and "STOP" in llm_text),
                  "step_id": self.agent.step_id})
