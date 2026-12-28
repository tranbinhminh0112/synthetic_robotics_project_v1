#!/usr/bin/env python3
"""Run one TIC-VLA inference on a single RGB frame, without Isaac Sim/DynaNav."""

import argparse
import json
import os
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DYNANAV = ROOT / "third_party/stage1/TIC-VLA/DynaNav"
DEFAULT_BASE_MODEL = ROOT / "data/raw/stage1/internvl3_1b"
DEFAULT_CHECKPOINT = ROOT / "data/raw/stage1/tic_vla_release/TIC-VLA-model.ckpt"
# Same frame/instruction as the InternVLA-N1 and StreamVLN smoke tests.
DEFAULT_SAMPLE = ROOT / "third_party/stage1/InternNav/assets/realworld_sample_data1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sample-dir", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--image", type=Path, help="Optional RGB image; defaults to first sample frame")
    parser.add_argument("--instruction", help="Optional instruction; defaults to sample instruction.txt")
    parser.add_argument("--robot-type", default="wheeled robot",
                        help='Prompt robot type; DynaNav uses "wheeled robot" (Nova Carter) or "legged robot"')
    parser.add_argument("--seed", type=int, default=0, help="TIC-VLA samples its VLM text (do_sample=True)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "stage1/results/ticvla")
    args = parser.parse_args()

    base_model, checkpoint, sample_dir = args.base_model.resolve(), args.checkpoint.resolve(), args.sample_dir.resolve()
    if not (base_model / "config.json").is_file():
        parser.error(f"Base model config not found: {base_model / 'config.json'}")
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")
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

    sys.path.insert(0, str(DYNANAV))
    os.chdir(DYNANAV)

    import torch
    from ticvla import TICVLA

    print(f"GPU available: {torch.cuda.is_available()}")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    print(f"Base model: {base_model}\nCheckpoint: {checkpoint}\nImage: {image_path}\nInstruction: {instruction}")
    torch.manual_seed(args.seed)

    # Same load path as DynaNav/behavior/nova_carter_test_ticvla.py.
    load_started = time.monotonic()
    model = TICVLA(model_path=str(base_model), device=args.device)
    state_dict = torch.load(checkpoint, map_location="cpu")["state_dict"]
    state_dict = {k[len("model."):]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    load_seconds = time.monotonic() - load_started

    # First step of an episode: robot at rest, no previous waypoints, no inference delay.
    # robot_state = [vx, vy, vz, yaw_speed, dx, dy]
    robot_state = torch.zeros(6)
    previous_waypoints_text = "From 0.0s to current timestamp time is 0.0s. No waypoints available."

    started = time.monotonic()
    response, waypoints, _, kv_cache_available, _ = model.predict(
        image_paths=[str(image_path)],
        instruction=instruction,
        robot_state=robot_state,
        current_step=0,
        time_delay=0.0,
        previous_waypoints_text=previous_waypoints_text,
        robot_type=args.robot_type,
    )
    elapsed = time.monotonic() - started
    waypoints = waypoints.float().cpu()

    payload = {
        "base_model": str(base_model),
        "checkpoint": str(checkpoint),
        "image": str(image_path),
        "instruction": instruction,
        "robot_type": args.robot_type,
        "seed": args.seed,
        "load_seconds": load_seconds,
        "elapsed_seconds": elapsed,
        "kv_cache_available": kv_cache_available,
        "vlm_text": response,
        "waypoints_shape": list(waypoints.shape),
        # Action-expert output in the robot frame (x forward, y left).
        "waypoints": waypoints.squeeze(0).tolist(),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / "last_sample_inference.json"
    report.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in payload.items() if k != "waypoints"}, indent=2, default=str))
    print(f"First/last waypoint: {payload['waypoints'][0]} / {payload['waypoints'][-1]}")
    print(f"Saved result: {report}")


if __name__ == "__main__":
    main()
