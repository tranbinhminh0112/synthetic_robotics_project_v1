#!/usr/bin/env python
"""Format study: R2R train episodes to mix into LoRA training ("replay").

Fine-tuning on a few routes of the test house alone made every format worse
than the base model (2026-10-09, docs/NOTES.md): the model learned the training
routes' habits and followed them instead of the instruction. Mixing in data of
the kind it was trained on (human R2R instructions, many other houses) is the
standard remedy. This picks N train episodes, at most one per trajectory, spread
round-robin over the train houses, and writes them as a VLN-CE episodes file
that fmt_study/render_habitat_paths.py renders into the same training format.
The test house is never a train house in R2R; it is excluded anyway.

    envs/vln-base/bin/python fmt_study/sample_r2r_replay.py --n 120 --seed 0 \
        --out data/fmt_study/replay/r2r_train_120.json.gz
"""
import argparse, gzip, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", default="data/raw/stage1/eval/datasets/r2r/train/train.json.gz")
    p.add_argument("--exclude-scene", default="zsNo4HB9uLZ")
    a = p.parse_args(argv)
    d = json.load(gzip.open(ROOT / a.source))
    rng = random.Random(a.seed)
    by_scene = {}
    for e in d["episodes"]:
        s = e["scene_id"].split("/")[-2]
        if s != a.exclude_scene:
            by_scene.setdefault(s, {}).setdefault(e["trajectory_id"], []).append(e)
    scenes = sorted(by_scene)
    pools = {s: [rng.choice(v) for v in by_scene[s].values()] for s in scenes}
    for s in scenes:
        rng.shuffle(pools[s])
    picked = []
    while len(picked) < a.n and any(pools.values()):
        for s in scenes:
            if pools[s] and len(picked) < a.n:
                picked.append(pools[s].pop())
    picked.sort(key=lambda e: (e["scene_id"], e["episode_id"]))     # one simulator per house when rendering
    missing = {e["scene_id"] for e in picked if not (ROOT / "data/mp3d/scene_datasets" / e["scene_id"]).is_file()}
    if missing:
        raise SystemExit(f"{len(missing)} scene(s) not on disk, e.g. {sorted(missing)[:3]}")
    d["episodes"] = picked
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(gzip.compress(json.dumps(d).encode(), mtime=0))
    print(f"{len(picked)} R2R train episodes from {len({e['scene_id'] for e in picked})} houses -> {a.out}")


if __name__ == "__main__":
    main()
