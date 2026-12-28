#!/usr/bin/env python
"""Format study, Stage 6: the language control for the eval set.

Writes a copy of a VLN-CE episodes file in which every episode gets the
instruction of ANOTHER episode (a seeded derangement over distinct
trajectories). Start, goal and scene are unchanged. A policy that follows the
words should drop sharply on this set; one that only learned "walk somewhere
plausible in this house" should not.

    envs/vln-base/bin/python fmt_study/shuffle_instructions.py fmt_study/eval/episodes_thin.json.gz \
        data/fmt_study/eval/episodes_thin_shuffled.json.gz --seed 0
"""
import argparse, gzip, json, random
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path); p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    d = json.load(gzip.open(a.src))
    eps = d["episodes"]
    rng = random.Random(a.seed)
    # Derangement over trajectories: no episode keeps an instruction written
    # for its own path (several R2R episodes share one trajectory).
    for _ in range(1000):
        perm = list(range(len(eps))); rng.shuffle(perm)
        if all(eps[i]["trajectory_id"] != eps[j]["trajectory_id"] for i, j in enumerate(perm)):
            break
    else:
        raise SystemExit("no derangement found (too few distinct trajectories)")
    instr = [eps[j]["instruction"] for j in perm]
    for e, ins in zip(eps, instr):
        e["instruction"] = ins
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(gzip.compress(json.dumps(d).encode(), mtime=0))
    print(f"{len(eps)} episodes, instructions deranged (seed {a.seed}) -> {a.out}")


if __name__ == "__main__":
    main()
