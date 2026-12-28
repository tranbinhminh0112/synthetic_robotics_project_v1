#!/usr/bin/env python
"""Format study, diagnostic: a LoRA adapter whose delta is exactly zero.

Copies an adapter directory and sets every lora_B to 0, so B @ A = 0: the
model it defines IS the base model. Evaluated through the same path as the
trained adapters (LORA=... scripts/run_streamvln_eval_mp3d.sh, i.e.
fmt_study/eval_lora.py), it must reproduce R0 episode for episode (the base
evaluator is deterministic: two R0 runs agreed on 300/300 episodes). If it
does not, the LoRA evaluation path itself lowers SR, not the training.

    stage1/envs/streamvln-blackwell/bin/python fmt_study/make_zero_lora.py <adapter_dir> <out_dir>
"""
import shutil, sys
from pathlib import Path

import torch


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and not f.name.startswith("adapter_model"):
            shutil.copy2(f, out / f.name)
    if (src / "adapter_model.safetensors").is_file():
        from safetensors.torch import load_file, save_file
        sd = load_file(src / "adapter_model.safetensors")
        save = lambda d: save_file(d, out / "adapter_model.safetensors")
    else:
        sd = torch.load(src / "adapter_model.bin", map_location="cpu")
        save = lambda d: torch.save(d, out / "adapter_model.bin")
    n = 0
    for k in sd:
        if "lora_B" in k:
            sd[k] = torch.zeros_like(sd[k]); n += 1
    assert n > 0, "no lora_B tensors found"
    save(sd)
    print(f"zeroed {n} lora_B tensors -> {out}")


if __name__ == "__main__":
    main()
