#!/usr/bin/env python
"""Format study, Stage 6: run upstream's streamvln_eval.py with a LoRA adapter attached.

Merging the adapter into the bf16 base weights is NOT equivalent: the LoRA
delta is far below bf16 resolution of most weights, so a merged model kept
only ~1% of the changed elements (cosine 0.16 to the true delta on the Stage 3
smoke adapter). Here the adapter stays unmerged: PEFT's LoRA layers add
B(Ax)*alpha/r to the activations at run time.

Only one thing changes in upstream's evaluator: after it loads the base model,
PEFT injects the adapter into it (PeftModel.from_pretrained, then the injected
base module is handed back, so the evaluator sees its usual class). Everything
else -- arguments, habitat loop, metrics -- is upstream's `eval()`.

Called by scripts/run_streamvln_eval_mp3d.sh when LORA=<adapter dir> is set;
the working directory is third_party/stage1/StreamVLN, as for the original.
"""
import os, sys
from pathlib import Path

STREAMVLN = Path.cwd() / "streamvln"
sys.path[:0] = [str(STREAMVLN), str(Path.cwd())]
sys.argv[0] = str(STREAMVLN / "streamvln_eval.py")

import streamvln_eval  # noqa: E402
from peft import PeftModel  # noqa: E402

LORA = os.environ["LORA"]
_orig = streamvln_eval.StreamVLNForCausalLM.from_pretrained


def _with_lora(*args, **kwargs):
    model = _orig(*args, **kwargs)
    peft_model = PeftModel.from_pretrained(model, LORA, is_trainable=False)
    print(f"[eval_lora] attached unmerged LoRA from {LORA}", flush=True)
    return peft_model.base_model.model


streamvln_eval.StreamVLNForCausalLM.from_pretrained = _with_lora
streamvln_eval.eval()
