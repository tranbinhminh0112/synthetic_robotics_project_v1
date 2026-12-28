#!/usr/bin/env python
"""Write/refresh fmt_study/manifest.json: every tool version the study depends on.

    envs/vln-base/bin/python fmt_study/write_manifest.py --seed 0
Fields set by later stages (scene, eval set, IoU, LoRA config) are merged in,
never overwritten unless passed again.
"""
import argparse, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def sh(cmd, cwd=None):
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e.__class__.__name__}"

def pyver(env, code):
    return sh([str(ROOT / env / "bin" / "python"), "-c", code])

def main(argv=None):
    p = argparse.ArgumentParser(); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", nargs="*", default=[], help="key=value (JSON value) merged into the manifest")
    a = p.parse_args(argv)
    path = ROOT / "fmt_study" / "manifest.json"
    m = json.loads(path.read_text()) if path.is_file() else {}
    m.update({
        "repo_commit": sh(["git", "rev-parse", "HEAD"], ROOT),
        "repo_dirty": bool(sh(["git", "status", "--porcelain"], ROOT)),
        "streamvln": {"commit": sh(["git", "rev-parse", "HEAD"], ROOT / "third_party/stage1/StreamVLN"),
                      "checkpoint": "data/raw/stage1/streamvln (StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3)",
                      "env": "stage1/envs/streamvln-blackwell",
                      "torch": pyver("stage1/envs/streamvln-blackwell", "import torch;print(torch.__version__)"),
                      "bitsandbytes": pyver("stage1/envs/streamvln-blackwell", "import bitsandbytes as b;print(b.__version__)")},
        "habitat": {"habitat_sim": pyver("stage1/envs/streamvln-blackwell", "import habitat_sim;print(habitat_sim.__version__)"),
                    "habitat_lab": pyver("stage1/envs/streamvln-blackwell", "import habitat;print(habitat.__version__)"),
                    "r2r_episodes": "data/raw/stage1/eval/datasets/r2r (VLN-CE R2R, dated 2020-04, matches the v1-3 checkpoint)"},
        "cosmos": {"vllm_omni_commit": sh(["git", "rev-parse", "HEAD"], ROOT / "third_party/stage2/vllm-omni"),
                   "weights": "data/raw/stage2/cosmos3_nano", "env": "envs/cosmos3"},
        "vipe": {"commit": sh(["git", "rev-parse", "HEAD"], ROOT / "third_party/stage2/vipe"),
                 "env": "envs/vipe -> ~/.local/share/vln_g1_envs/vipe (CUDA 12.8)"},
        "qwen": {"model": "/home/ubuntu/models/Qwen3.8-27B-FP8", "server": "vLLM via vlm_inference_qwen3.8"},
        "camera": {"width": 640, "height": 480, "hfov_deg": 79, "height_m": 1.25,
                   "note": "G1 head camera == VLN-CE default sensor; one camera for every group"},
        "actions": {"forward_m": 0.25, "turn_deg": 15, "codes": {"0": "STOP", "1": "forward", "2": "left", "3": "right"}},
        "seed": a.seed,
    })
    for kv in a.set:
        k, v = kv.split("=", 1); m[k] = json.loads(v)
    path.write_text(json.dumps(m, indent=2) + "\n")
    print(json.dumps(m, indent=2))

if __name__ == "__main__":
    sys.exit(main())
