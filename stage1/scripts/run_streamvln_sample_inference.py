#!/usr/bin/env python3
"""Run one StreamVLN inference on a single RGB frame (no simulator)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
STREAMVLN = ROOT / "third_party/stage1/StreamVLN"
DEFAULT_MODEL = ROOT / "data/raw/stage1/streamvln"
# Same frame/instruction as the InternVLA-N1 smoke test so outputs are comparable.
DEFAULT_SAMPLE = ROOT / "third_party/stage1/InternNav/assets/realworld_sample_data1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--sample-dir", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--image", type=Path, help="Optional RGB image; defaults to first sample frame")
    parser.add_argument("--instruction", help="Optional instruction; defaults to sample instruction.txt")
    parser.add_argument("--attention", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa")
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--num-history", type=int, default=8)
    parser.add_argument("--num-future-steps", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "stage1/results/streamvln")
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

    sys.path.insert(0, str(STREAMVLN / "streamvln"))
    sys.path.insert(0, str(STREAMVLN))
    os.chdir(STREAMVLN)

    import torch
    import transformers
    from model.stream_video_vln import StreamVLNForCausalLM
    from streamvln_agent import VLNEvaluator

    print(f"GPU available: {torch.cuda.is_available()}")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    print(f"Model: {model_dir}\nImage: {image_path}\nInstruction: {instruction}")

    load_started = time.monotonic()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(model_dir), model_max_length=4096, padding_side="right")
    config = transformers.AutoConfig.from_pretrained(str(model_dir))
    # The released shards contain the full SigLIP tower (see local siglip_encoder patch),
    # so build it locally instead of fetching google/siglip-* from the Hub.
    config.streamvln_vision_in_checkpoint = True
    model = StreamVLNForCausalLM.from_pretrained(
        str(model_dir),
        attn_implementation=args.attention,
        torch_dtype=torch.bfloat16,
        config=config,
        low_cpu_mem_usage=False,
    )
    model.model.num_history = args.num_history
    model.reset(1)
    model.requires_grad_(False)
    model.to(args.device)
    model.eval()
    load_seconds = time.monotonic() - load_started

    class AgentArgs:
        num_frames = args.num_frames
        num_history = args.num_history
        num_future_steps = args.num_future_steps

    # Intrinsic from upstream streamvln_agent.py; StreamVLN currently uses RGB only.
    sensors = {
        "rgb_height": 1.25,
        "camera_intrinsic": np.array([
            [192.0, 0.0, 191.42857143, 0.0],
            [0.0, 192.0, 191.42857143, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]),
    }
    agent = VLNEvaluator(sensors, model=model, tokenizer=tokenizer, args=AgentArgs)
    agent.reset_memory()

    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    print(f"RGB={rgb.shape}; attention={args.attention}")
    started = time.monotonic()
    with torch.inference_mode():
        actions, generate_seconds, llm_output = agent.step(0, rgb, instruction, run_model=True)
    elapsed = time.monotonic() - started

    payload = {
        "model": str(model_dir),
        "image": str(image_path),
        "instruction": instruction,
        "attention": args.attention,
        "load_seconds": load_seconds,
        "elapsed_seconds": elapsed,
        "generate_seconds": generate_seconds,
        "output_action": actions,  # 0 STOP, 1 forward 25cm, 2 left 15deg, 3 right 15deg
        "llm_text": llm_output,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / "last_sample_inference.json"
    report.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(json.dumps(payload, indent=2, default=str))
    print(f"Saved result: {report}")


if __name__ == "__main__":
    main()
