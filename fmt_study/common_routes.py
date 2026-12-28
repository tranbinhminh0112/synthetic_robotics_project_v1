#!/usr/bin/env python
"""Format study, Stage 5: restrict every condition to the routes all of them kept.

R2/R3 drop routes the G1 could not follow closely enough (g1_to_streamvln.py)
and R3 also loses clips to the ViPE pose QC, so the raw folders hold different
route sets. Training each LoRA on its own set would mix "format" with "which
routes". This writes, for each input folder, <out>/<name>/annotations.json
holding only the common routes, with `images` symlinked to the original.

    envs/vln-base/bin/python fmt_study/common_routes.py --out data/fmt_study/train \
        R1=data/fmt_study/R1_scan R2=data/fmt_study/R2_replica_raw R3=data/fmt_study/R3_replica_cosmos
"""
import argparse, json, os
from pathlib import Path


def upstream_actions(actions):
    """Upstream's loader reads `actions[1:] + [0]` (vln_action_dataset.py:743): the list
    must start with a -1 placeholder and carry no final STOP. Annotations written
    before 2026-10-09 hold [action at frame 0, ..., 0]; convert those."""
    if actions[0] == -1:
        return actions
    assert actions[-1] == 0, actions[-3:]
    return [-1] + actions[:-1]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("folders", nargs="+", help="NAME=path")
    a = p.parse_args(argv)
    sets = {}
    for spec in a.folders:
        name, path = spec.split("=", 1)
        sets[name] = (Path(path), json.loads((Path(path) / "annotations.json").read_text()))
    common = set.intersection(*({x["id"] for x in ann} for _, ann in sets.values()))
    if not common:
        raise SystemExit("no route is kept by every condition")
    for name, (path, ann) in sets.items():
        d = a.out / name; d.mkdir(parents=True, exist_ok=True)
        keep = [dict(x, actions=upstream_actions(x["actions"])) for x in ann if x["id"] in common]
        (d / "annotations.json").write_text(json.dumps(keep, indent=1))
        link = d / "images"
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(os.path.relpath(path.resolve() / "images", d.resolve()), link)
        print(f"  {name}: {len(keep)}/{len(ann)} routes, {sum(len(x['instructions']) for x in keep)} instructions")
    (a.out / "common_routes.json").write_text(json.dumps(sorted(common), indent=1))
    print(f"{len(common)} common routes -> {a.out}")


if __name__ == "__main__":
    main()
