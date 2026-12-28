#!/usr/bin/env python3
"""Run one InternVLA-N1 DualVLN inference on the upstream RGB sample."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
INTERNNAV = ROOT / "third_party/stage1/InternNav"
ASSETS = INTERNNAV / "assets"
DEFAULT_MODEL = ROOT / "data/raw/stage1/internvla_n1_dualvln"
DEFAULT_SAMPLE = ASSETS / "realworld_sample_data1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--sample-dir", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--image", type=Path, help="Optional RGB image; defaults to first sample frame")
    parser.add_argument("--instruction", help="Optional instruction; defaults to sample instruction.txt")
    parser.add_argument("--depth-meters", type=float, default=10.0,
                        help="Placeholder depth because upstream sample has no depth (default: 10m)")
    parser.add_argument("--attention", choices=["flash_attention_2", "sdpa"], default="flash_attention_2")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "stage1/results/internvla_n1")
    args = parser.parse_args()

    model_dir, sample_dir = args.model.resolve(), args.sample_dir.resolve()
    if not (model_dir / "config.json").is_file():
        parser.error(f"Model config not found: {model_dir / 'config.json'}")
    if args.image:
        image_path = args.image.resolve()
    else:
        frames = sorted(sample_dir.glob("debug_raw_*.jpg"))
        if not frames:
            parser.error(f"No debug_raw_*.jpg sample frames in {sample_dir}")
        image_path = frames[0]
    if not image_path.is_file():
        parser.error(f"Image not found: {image_path}")

    instruction = args.instruction
    if instruction is None:
        instruction_file = sample_dir / "instruction.txt"
        if not instruction_file.is_file():
            parser.error(f"Instruction file not found: {instruction_file}; pass --instruction")
        instruction = instruction_file.read_text().strip()

    sys.path.insert(0, str(INTERNNAV))
    # InternNav currently resolves its Depth Anything checkpoint relative to
    # the repository working directory.
    os.chdir(INTERNNAV)
    os.environ["INTERNNAV_ATTN_IMPLEMENTATION"] = args.attention
    os.environ["INTERNNAV_OUTPUT_DIR"] = str(args.output_dir.resolve())

    import torch
    from internnav.agent.internvla_n1_agent_realworld import InternVLAN1AsyncAgent

    class AgentArgs:
        device = args.device
        model_path = str(model_dir)
        resize_w = 384
        resize_h = 384
        num_history = 8
        plan_step_gap = 4
        camera_intrinsic = np.array([
            [386.5, 0.0, 328.9, 0.0],
            [0.0, 386.5, 244.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])

    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    # The official sample contains no aligned depth. This placeholder lets us
    # smoke-test both model stages, but its trajectory is not benchmark-valid.
    depth = np.full(rgb.shape[:2], args.depth_meters, dtype=np.float32)
    pose = np.eye(4, dtype=np.float32)

    print(f"GPU available: {torch.cuda.is_available()}")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    print(f"Model: {model_dir}\nImage: {image_path}\nInstruction: {instruction}")
    print(f"RGB={rgb.shape}; placeholder depth={args.depth_meters:g}m; attention={args.attention}")
    started = time.monotonic()
    agent = InternVLAN1AsyncAgent(AgentArgs)
    agent.reset()
    with torch.inference_mode():
        result = agent.step(rgb, depth, pose, instruction, intrinsic=AgentArgs.camera_intrinsic)
    elapsed = time.monotonic() - started

    trajectory = getattr(result, "output_trajectory", None)
    action = getattr(result, "output_action", None)
    payload = {
        "model": str(model_dir),
        "image": str(image_path),
        "instruction": instruction,
        "depth_input": {"type": "placeholder", "meters": args.depth_meters},
        "elapsed_seconds": elapsed,
        "output_action": action,
        "output_trajectory": trajectory.tolist() if trajectory is not None else None,
        "output_pixel": getattr(result, "output_pixel", None),
        "vlm_text": getattr(agent, "llm_output", ""),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / "last_sample_inference.json"
    report.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(json.dumps(payload, indent=2, default=str))
    print(f"Saved result: {report}")


if __name__ == "__main__":
    main()
