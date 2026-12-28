#!/usr/bin/env python
"""Navigation on a general VLM: InternVL3-1B + a discrete action head.

InternVL3-1B (OpenGVLab, ViT-300M + Qwen2.5-0.5B) has never been trained to
navigate. Instead of making it write actions as text, its last hidden state
feeds a small MLP head that predicts the next `--future` VLN-CE actions
(0 STOP, 1 forward 0.25 m, 2 left 15 deg, 3 right 15 deg), the same targets
StreamVLN learns. The ViT and projector stay frozen; the LLM is frozen, LoRA,
or fully trained (--llm). Same idea as TIC-VLA / InternVLA-N1: VLM for
understanding, separate head for actions.

Data: StreamVLN trajectory folders (<dir>/annotations.json + images/<vid>/rgb),
actions in upstream's convention ([-1, a_0, ...]; target at frame k is
`actions[1:] + [0]`, vln_action_dataset.py:743). Several folders may be given.
Input per step: `--frames` RGB frames (earlier ones spread evenly over the
past, the last one current) + the instruction.

Eval: closed loop in Habitat with StreamVLN's own VLN-CE config and episode
file, metrics from the same measures, result.json in the evaluator's format
(fmt_study/summarize.py reads it).

    PY=stage1/envs/streamvln-blackwell/bin/python
    $PY fmt_study/ivl_nav.py train --data <dir>[,<dir>...] --out <ckpt_dir> --steps 2000 --seed 0
    $PY fmt_study/ivl_nav.py eval --ckpt <ckpt_dir> --episodes <episodes.json.gz> --out <eval_dir>
"""
from __future__ import annotations

import argparse, gzip, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/raw/stage1/internvl3_1b"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
N_ACT = 4


# ----------------------------------------------------------------------------- model
class NavIVL(nn.Module):
    def __init__(self, base=BASE, llm="lora", lora_r=16, future=4, frames=6):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.vlm = AutoModel.from_pretrained(str(base), torch_dtype=torch.bfloat16, trust_remote_code=True,
                                             use_flash_attn=False, low_cpu_mem_usage=True)
        self.tok = AutoTokenizer.from_pretrained(str(base), trust_remote_code=True, use_fast=False)
        self.tok.padding_side = "right"          # forward() reads the last real token at mask.sum()-1
        self.vlm.img_context_token_id = self.tok.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.future, self.frames, self.llm_mode = future, frames, llm
        for p in self.vlm.parameters():
            p.requires_grad = False
        if llm == "lora":
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
            self.vlm.language_model = get_peft_model(self.vlm.language_model, cfg)
        elif llm == "full":
            for p in self.vlm.language_model.parameters():
                p.requires_grad = True
        hid = self.vlm.config.llm_config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, 512), nn.GELU(), nn.Linear(512, future * N_ACT))
        self.n_img_tok = self.vlm.num_image_token
        self.system = self.vlm.system_message

    def prompt(self, instruction):
        img = "<img>" + "<IMG_CONTEXT>" * self.n_img_tok + "</img>"
        frames = "\n".join(f"Frame {i + 1}{' (current)' if i == self.frames - 1 else ''}: {img}" for i in range(self.frames))
        user = (f"You are a robot navigating indoors. Camera frames, oldest to current:\n{frames}\n"
                f"Instruction: {instruction.strip()}\nDecide the next movements.")
        return (f"<|im_start|>system\n{self.system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
                f"<|im_start|>assistant\n")

    def forward(self, pixel_values, instructions):
        """pixel_values: (B, frames, 3, 448, 448). Returns logits (B, future, 4)."""
        B = pixel_values.shape[0]
        enc = self.tok([self.prompt(t) for t in instructions], return_tensors="pt", padding=True)
        dev = pixel_values.device
        ids, mask = enc.input_ids.to(dev), enc.attention_mask.to(dev)
        pv = pixel_values.flatten(0, 1).to(torch.bfloat16)
        flags = torch.ones(pv.shape[0], 1, dtype=torch.long, device=dev)
        out = self.vlm(pixel_values=pv, input_ids=ids, attention_mask=mask, image_flags=flags,
                       output_hidden_states=True, return_dict=True)
        h = out.hidden_states[-1]                                    # (B, N, hid)
        last = mask.sum(1) - 1                                       # right padding
        feat = h[torch.arange(B, device=dev), last].float()
        return self.head(feat).view(B, self.future, N_ACT)

    def trainable_state(self):
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}


def to_pixels(img, size=448):
    from PIL import Image
    im = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    a = np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
    a = (a - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy()).float()


def frame_ids(t, k):
    """k frame indices for step t: k-1 spread over [0, t), then t; repeats when t is small."""
    if t == 0:
        return [0] * k
    past = np.linspace(0, t - 1, k - 1).round().astype(int).tolist()
    return past + [t]


# ----------------------------------------------------------------------------- data
class NavData(torch.utils.data.Dataset):
    def __init__(self, folders, frames, future):
        self.items, self.frames, self.future = [], frames, future
        for f in folders:
            f = Path(f)
            for ep in json.loads((f / "annotations.json").read_text()):
                acts = ep["actions"]
                assert acts[0] == -1, f"{f}: actions not in upstream convention (run common_routes.py)"
                labels = acts[1:] + [0]
                rgb = f / ep["video"] / "rgb"
                files = sorted(os.listdir(rgb))
                assert len(files) == len(labels), (rgb, len(files), len(labels))
                ins = ep["instructions"] if isinstance(ep["instructions"], list) else [ep["instructions"]]
                for text in ins:
                    for t in range(len(labels)):
                        self.items.append((str(rgb), files, text, labels, t))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        rgb, files, text, labels, t = self.items[i]
        px = torch.stack([to_pixels(Image.open(os.path.join(rgb, files[j]))) for j in frame_ids(t, self.frames)])
        y = [labels[t + d] if t + d < len(labels) else -100 for d in range(self.future)]
        return px, text, torch.tensor(y)


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch], torch.stack([b[2] for b in batch])


# ----------------------------------------------------------------------------- train
def train(a):
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = NavData(a.data.split(","), a.frames, a.future)
    labels = torch.tensor([it[3][it[4]] for it in data.items])
    print(f"{len(data)} samples from {a.data}; current-action mix STOP/F/L/R = "
          f"{[round(float((labels == c).float().mean()), 3) for c in range(N_ACT)]}", flush=True)
    model = NavIVL(llm=a.llm, lora_r=a.lora_r, future=a.future, frames=a.frames).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.1f} M (llm={a.llm})", flush=True)
    opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head")], "lr": a.head_lr},
                             {"params": [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head")], "lr": a.lr}],
                            weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, a.warmup)) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    step = 0
    ck = sorted(out.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if ck:   # resume
        st = torch.load(ck[-1], map_location="cpu")
        model.load_state_dict(st["trainable"], strict=False); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); step = st["step"]
        print(f"resumed from {ck[-1]}", flush=True)
    g = torch.Generator(); g.manual_seed(a.seed + step)
    loader = torch.utils.data.DataLoader(data, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                                         collate_fn=collate, drop_last=True, generator=g, persistent_workers=a.workers > 0)
    # STOP is ~2-3% of labels (one per trajectory): up-weight it, as NaVILA rebalances STOP
    w = torch.ones(N_ACT); w[0] = a.stop_weight
    lossf = nn.CrossEntropyLoss(weight=w.cuda(), ignore_index=-100)
    model.train(); t0 = time.time(); log = open(out / "train_log.jsonl", "a")
    while step < a.steps:
        for px, text, y in loader:
            if step >= a.steps:
                break
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(px.cuda(non_blocking=True), text)
            loss = lossf(logits.float().reshape(-1, N_ACT), y.cuda().reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); step += 1
            acc = float((logits[:, 0].argmax(-1).cpu() == y[:, 0]).float().mean())
            if step % 10 == 0 or step == 1:
                rec = {"step": step, "loss": round(loss.item(), 4), "acc_next": round(acc, 3),
                       "lr": sched.get_last_lr()[1] if len(sched.get_last_lr()) > 1 else sched.get_last_lr()[0],
                       "s_per_step": round((time.time() - t0) / step, 2)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if step % a.save_steps == 0 or step == a.steps:
                torch.save({"trainable": model.trainable_state(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "step": step}, out / f"step_{step}.pt")
                for old in sorted(out.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))[:-2]:
                    old.unlink()
    torch.save(model.trainable_state(), out / "final.pt")
    (out / "config.json").write_text(json.dumps({"llm": a.llm, "lora_r": a.lora_r, "future": a.future,
                                                 "frames": a.frames, "steps": a.steps, "seed": a.seed,
                                                 "data": a.data, "lr": a.lr, "head_lr": a.head_lr,
                                                 "stop_weight": a.stop_weight}, indent=1))
    print(f"saved {out / 'final.pt'}", flush=True)


# ----------------------------------------------------------------------------- eval
def evaluate(a):
    os.environ["STREAMVLN_SAMPLE_EPISODES"] = str(Path(a.episodes).resolve())   # never a stale value from the shell
    os.environ["STREAMVLN_SCENE_DATASETS"] = str(ROOT / "data/mp3d/scene_datasets")
    sys.path[:0] = [str(ROOT / "third_party/stage1/StreamVLN/streamvln"), str(ROOT / "third_party/stage1/StreamVLN")]
    import habitat
    from habitat import Env
    from habitat_extensions import measures  # noqa: F401  (registers the VLN-CE measures)
    from habitat_baselines.config.default import get_config as get_habitat_config

    cfgj = json.loads((Path(a.ckpt) / "config.json").read_text())
    model = NavIVL(llm=cfgj["llm"], lora_r=cfgj["lora_r"], future=cfgj["future"], frames=cfgj["frames"]).cuda().eval()
    missing, unexpected = model.load_state_dict(torch.load(Path(a.ckpt) / "final.pt", map_location="cpu"), strict=False)
    assert not unexpected, unexpected[:3]
    cfg_path = ROOT / "third_party/stage1/StreamVLN/config/vln_r2r_sample.yaml"
    config = get_habitat_config(str(cfg_path))
    with habitat.config.read_write(config):
        config.habitat.dataset.split = "val_unseen"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res_file = out / "result.json"
    done = set()
    if res_file.is_file():
        done = {(json.loads(l)["scene_id"], json.loads(l)["episode_id"]) for l in res_file.read_text().splitlines() if l.strip()}
    env = Env(config=config)
    eps = sorted(env.episodes, key=lambda e: (e.scene_id, int(e.episode_id)))
    for i, ep in enumerate(eps):
        scene = ep.scene_id.split("/")[-2]
        if (scene, ep.episode_id) in done:
            continue
        env.current_episode = ep
        obs = env.reset()
        frames, steps, queue = [], 0, []
        while not env.episode_over:
            frames.append(to_pixels(obs["rgb"]))
            if not queue:
                px = torch.stack([frames[j] for j in frame_ids(len(frames) - 1, model.frames)])[None].cuda()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(px, [ep.instruction.instruction_text])
                queue = logits[0].argmax(-1).tolist()[: a.exec_chunk]
            act = queue.pop(0)
            obs = env.step(act)
            steps += 1
            if act == 0:
                break
        m = env.get_metrics()
        r = {"scene_id": scene, "episode_id": ep.episode_id, "success": m["success"], "spl": m["spl"],
             "os": m["oracle_success"], "ne": m["distance_to_goal"], "steps": steps,
             "episode_instruction": ep.instruction.instruction_text}
        with open(res_file, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"[{i + 1}/{len(eps)}] {scene}_{ep.episode_id} success {m['success']:.0f} ne {m['distance_to_goal']:.2f} steps {steps}", flush=True)
    env.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--data", required=True, help="comma-separated StreamVLN trajectory folders")
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--llm", choices=["frozen", "lora", "full"], default="lora")
    t.add_argument("--lora-r", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-4, help="LLM (LoRA/full) learning rate")
    t.add_argument("--head-lr", type=float, default=1e-3)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--frames", type=int, default=6)
    t.add_argument("--future", type=int, default=4)
    t.add_argument("--save-steps", type=int, default=250)
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--stop-weight", type=float, default=5.0, help="loss weight of STOP (rare label)")
    e = sp.add_parser("eval")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--episodes", required=True, help="VLN-CE episodes .json.gz (e.g. fmt_study/eval/episodes.json.gz)")
    e.add_argument("--out", required=True)
    e.add_argument("--exec-chunk", type=int, default=1, help="predicted actions executed per forward pass")
    a = p.parse_args(argv)
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
