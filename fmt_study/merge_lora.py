#!/usr/bin/env python
"""Format study, Stage 6: fold a LoRA checkpoint into the base StreamVLN weights.

fmt_study/train_lora.sh writes a PEFT adapter (adapter_model.bin) plus the
non-LoRA trainables; upstream's evaluator only loads a full model directory
(streamvln_eval.py:525-540). Rather than patch the evaluator, the adapter is
merged here and the result saved as a full model directory, so every condition
(R0 base, R1-R3 LoRA) is evaluated by the same unmodified script.

The base is loaded exactly as the evaluator loads it (bf16,
streamvln_vision_in_checkpoint=True); tokenizer files are copied from the base.

    stage1/envs/streamvln-blackwell/bin/python fmt_study/merge_lora.py <lora_ckpt_dir> <out_dir>
"""
from __future__ import annotations

import argparse, json, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/raw/stage1/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3"
TOKENIZER_FILES = ["added_tokens.json", "merges.txt", "special_tokens_map.json", "tokenizer_config.json",
                   "tokenizer.json", "vocab.json", "generation_config.json"]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("lora", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=BASE)
    a = p.parse_args(argv)
    sys.path[:0] = [str(ROOT / "third_party/stage1/StreamVLN/streamvln"), str(ROOT / "third_party/stage1/StreamVLN")]
    os.environ.setdefault("HF_HOME", str(ROOT / "stage1/cache/huggingface"))
    import torch, transformers
    from peft import PeftModel
    from model.stream_video_vln import StreamVLNForCausalLM  # upstream imports relative to streamvln/

    config = transformers.AutoConfig.from_pretrained(a.base)
    config.streamvln_vision_in_checkpoint = True
    model = StreamVLNForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16, config=config,
                                                 low_cpu_mem_usage=False)
    model = PeftModel.from_pretrained(model, a.lora)
    model = model.merge_and_unload()
    extra = torch.load(a.lora / "non_lora_trainables.bin", map_location="cpu")
    extra = {k.split("base_model.model.", 1)[-1]: v for k, v in extra.items()}
    if extra:
        missing, unexpected = model.load_state_dict(extra, strict=False)
        assert not unexpected, unexpected[:5]
    print(f"merged {a.lora}  (+{len(extra)} non-LoRA tensors)", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out, safe_serialization=True, max_shard_size="5GB")
    for f in TOKENIZER_FILES:
        if (a.base / f).is_file():
            shutil.copy2(a.base / f, a.out / f)
    (a.out / "merged_from.json").write_text(json.dumps({"base": str(a.base), "lora": str(a.lora.resolve())}, indent=1))
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
