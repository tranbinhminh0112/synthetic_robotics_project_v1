#!/usr/bin/env python
"""Format study, Stage 1: freeze the test set of ONE house before any data exists.

Writes fmt_study/eval/episodes.json.gz (every val_unseen episode of the house,
VLN-CE format, read by StreamVLN's evaluator), episodes_thin.json.gz (a small
subset for the pipeline smoke run: one episode per distinct trajectory) and
forbidden_pairs.json (start/goal of every trajectory, for Stage 2 to avoid),
plus a sha256 of each. Do not reopen these files until Stage 6.

    envs/vln-base/bin/python fmt_study/freeze_eval.py --scene zsNo4HB9uLZ --thin 10 --seed 0
"""
import argparse, gzip, hashlib, json, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True); p.add_argument("--thin", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--source", default="data/raw/stage1/eval/datasets/r2r/val_unseen/val_unseen.json.gz")
    a = p.parse_args(argv)
    src = json.load(gzip.open(ROOT / a.source))
    eps = [e for e in src["episodes"] if e["scene_id"].split("/")[-2] == a.scene]
    out = ROOT / "fmt_study" / "eval"
    def dump(name, episodes):
        d = dict(src); d["episodes"] = episodes
        raw = json.dumps(d).encode()
        (out / name).write_bytes(gzip.compress(raw, mtime=0))
        return hashlib.sha256((out / name).read_bytes()).hexdigest()
    by_traj = {}
    for e in eps: by_traj.setdefault(e["trajectory_id"], []).append(e)
    rng = random.Random(a.seed)
    trajs = sorted(by_traj); rng.shuffle(trajs)
    thin = [rng.choice(by_traj[t]) for t in trajs[: a.thin]]
    pairs = [{"trajectory_id": t, "start": by_traj[t][0]["start_position"],
              "goal": by_traj[t][0]["goals"][0]["position"],
              "reference_path": by_traj[t][0]["reference_path"]} for t in sorted(by_traj)]
    (out / "forbidden_pairs.json").write_text(json.dumps(pairs, indent=1))
    info = {"scene": a.scene, "source": a.source, "episodes": len(eps), "trajectories": len(by_traj),
            "thin_episodes": len(thin), "thin_ids": [e["episode_id"] for e in thin],
            "sha256": {"episodes.json.gz": dump("episodes.json.gz", eps),
                       "episodes_thin.json.gz": dump("episodes_thin.json.gz", thin),
                       "forbidden_pairs.json": hashlib.sha256((out / "forbidden_pairs.json").read_bytes()).hexdigest()}}
    (out / "frozen.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))

if __name__ == "__main__":
    main()
