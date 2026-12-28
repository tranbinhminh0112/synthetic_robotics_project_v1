#!/usr/bin/env python
"""Format study, Stage 4: turn the G1's continuous video into StreamVLN trajectories.

R1 (rendered from the scan) fixes the canonical discretisation: one pose per
VLN-CE action (forward 0.25 m / turn 15 deg), saved in <R1>/images/<id>/poses.json.
For R2 (raw replica) and R3 (replica re-rendered by Cosmos) the SAME actions and
instructions are kept and, for every R1 pose, the G1 frame whose CAMERA is
closest in position and heading is taken (frame order kept monotonic). So the
three formats differ only in their pixels, and how far the G1 frame sits from
the pose it stands for is measured and reported (`pose violations`).

Frames: Habitat (y-up, heading 0 = -z) -> MuJoCo replica: (x, -z); heading h
-> yaw = atan2(cos h, -sin h). A MuJoCo camera looks along its own -z.

    envs/mjlab/bin/python fmt_study/g1_to_streamvln.py --config configs/fmt_study/g1_to_streamvln.yaml \
        --source raw --out data/fmt_study/R2_replica_raw --seed 0
    ... --source cosmos --cosmos-dir data/fmt_study/R3_cosmos --qc data/fmt_study/R3_qc_pose.jsonl \
        --out data/fmt_study/R3_replica_cosmos

Cosmos output is read per clip, <cosmos-dir>/<clip_id>/<variant>.mp4, and each
clip is cut to min(video frames, pose frames). Clips rejected by the ViPE pose
QC (--qc) are left out of the candidate frames, so the poses they covered show
up as violations and the route is dropped if too many are lost.
"""
from __future__ import annotations

import argparse, glob, json, math, sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from g1_vln.common.provenance import RunContext  # noqa: E402


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def hab_pose_to_mj(p):
    x, _y, z = p["position"]; qx, qy, qz, qw = p["rotation_xyzw"]
    h = 2.0 * math.atan2(qy, qw)                      # rotation about +y
    return np.array([x, -z]), math.atan2(math.cos(h), -math.sin(h))


def fit(img, W, H):
    """Centre-crop to the W:H aspect before resizing. Cosmos' 256p bucket is
    320x256 (5:4); stretching it to 4:3 would squeeze the scene by ~6%, cropping
    keeps the horizontal field of view (the one that matters for heading) exact
    and trims ~3% top and bottom. Raw 640x480 frames pass through unchanged."""
    h, w = img.shape[:2]
    if abs(w / h - W / H) < 1e-3:
        return img
    if w / h < W / H:                                   # too tall: crop rows
        nh = int(round(w * H / W)); y0 = (h - nh) // 2
        return img[y0:y0 + nh]
    nw = int(round(h * W / H)); x0 = (w - nw) // 2      # too wide: crop columns
    return img[:, x0:x0 + nw]


def load_g1(clips_root: Path, rid: str, source: str, cosmos_dir, variant: str, rejected: set):
    """Concatenated camera positions, yaws and RGB frames of one route's clips."""
    import mediapy
    dirs = sorted(glob.glob(str(clips_root / f"{rid}_c*")), key=lambda d: int(d.rsplit("_c", 1)[1]))
    pos, yaw, frames, used = [], [], [], []
    for d in map(Path, dirs):
        if d.name in rejected:
            continue
        T = np.load(d / "poses.npz")["camera_T_world"]
        video = d / "rgb.mp4" if source == "raw" else Path(cosmos_dir) / d.name / f"{variant}.mp4"
        if not video.is_file():
            print(f"    {d.name}: no {video.name}, left out", flush=True)
            continue
        fr = mediapy.read_video(str(video))
        n = min(len(fr), len(T))
        fwd = -T[:n, :3, 2]                            # camera looks along its -z
        pos.append(T[:n, :2, 3]); yaw.append(np.arctan2(fwd[:, 1], fwd[:, 0])); frames.append(fr[:n])
        used.append(d.name)
    if not used:
        return used, np.zeros((0, 2)), np.zeros(0), None
    return used, np.concatenate(pos), np.concatenate(yaw), frames


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "fmt_study" / "g1_to_streamvln.yaml")
    p.add_argument("--source", choices=["raw", "cosmos"], required=True)
    p.add_argument("--cosmos-dir", type=Path, default=None)
    p.add_argument("--r1-dir", type=Path, default=None, help="override r1_dir")
    p.add_argument("--clips-dir", type=Path, default=None, help="override g1_clips_dir")
    p.add_argument("--variant", default="home_daylight", help="Cosmos variant name (file stem)")
    p.add_argument("--qc", type=Path, default=None, help="qc_pose.py jsonl; rejected clips are left out")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results-root", type=Path, default=ROOT / "results")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    from PIL import Image
    r1 = a.r1_dir or ROOT / cfg["r1_dir"]
    clips_root = a.clips_dir or ROOT / cfg["g1_clips_dir"]
    ann = json.loads((r1 / "annotations.json").read_text())
    w_head = float(cfg["heading_weight_m_per_rad"])
    max_pos, max_head = float(cfg["violation_pos_m"]), math.radians(float(cfg["violation_heading_deg"]))
    W, H = int(cfg["width"]), int(cfg["height"])
    ctx = RunContext.open(results_root=a.results_root, subdir=cfg["results_subdir"] + f"/{a.source}", seed=a.seed,
                          config=cfg, config_path=a.config, root=ROOT, extra={"source": a.source, "out": str(a.out)})
    rejected = set()
    if a.qc:
        rows = [json.loads(l) for l in a.qc.read_text().splitlines() if l.strip()]
        rejected = {r["clip_id"] for r in rows if not r.get("accepted")}
        print(f"pose QC: {len(rejected)}/{len(rows)} clips rejected", flush=True)
    out_ann, report = [], []
    for item in ann:
        rid = item["id"]
        poses = json.loads((r1 / item["video"] / "poses.json").read_text())
        assert len(poses) == len(item["actions"]), (rid, len(poses), len(item["actions"]))
        used, gpos, gyaw, frames = load_g1(clips_root, rid, a.source, a.cosmos_dir,
                                           a.variant, rejected)
        if not used:
            report.append({"id": rid, "kept": False, "reason": "no usable clips"})
            print(f"  {rid}: no usable clips  DROPPED", flush=True)
            continue
        frames = np.concatenate([np.asarray(f) for f in frames])
        n = len(gpos)
        idx, pe, he = [], [], []
        k = 0
        for ps in poses:
            tp, ty = hab_pose_to_mj(ps)
            cand = np.arange(k, n)
            cost = np.linalg.norm(gpos[cand] - tp, axis=1) + w_head * np.abs(
                np.arctan2(np.sin(gyaw[cand] - ty), np.cos(gyaw[cand] - ty)))
            j = int(cand[int(np.argmin(cost))])
            idx.append(j); k = j
            pe.append(float(np.linalg.norm(gpos[j] - tp))); he.append(abs(wrap(float(gyaw[j]) - ty)))
        lo_i, hi_i = int(cfg.get("ignore_first_poses", 0)), len(idx) - int(cfg.get("ignore_last_poses", 0))
        viol = [i for i in range(lo_i, hi_i) if pe[i] > max_pos or he[i] > max_head]
        vdir = a.out / "images" / rid / "rgb"; vdir.mkdir(parents=True, exist_ok=True)
        for i, j in enumerate(idx):
            Image.fromarray(fit(frames[j], W, H)).resize((W, H), Image.BICUBIC).save(vdir / f"{i:03d}.jpg", quality=95)
        frac = len(viol) / max(1, hi_i - lo_i)
        keep = frac <= float(cfg["max_violation_fraction"])
        report.append({"id": rid, "frames": len(idx), "pos_err_m_mean": round(float(np.mean(pe)), 3),
                       "pos_err_m_max": round(float(np.max(pe)), 3),
                       "heading_err_deg_mean": round(math.degrees(float(np.mean(he))), 2),
                       "violations": len(viol), "violation_fraction": round(frac, 3), "clips_used": len(used),
                       "kept": keep})
        if keep:
            out_ann.append({"id": rid, "video": f"images/{rid}", "instructions": item["instructions"],
                            "actions": item["actions"]})
        print(f"  {rid}: {len(idx)} frames  pos err mean {np.mean(pe):.2f} m (max {np.max(pe):.2f})  "
              f"heading err mean {math.degrees(np.mean(he)):.1f} deg  violations {len(viol)} ({frac:.0%})  "
              f"{'kept' if keep else 'DROPPED'}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "annotations.json").write_text(json.dumps(out_ann, indent=1))
    ctx.write_json("selection_report.json", {"routes": report, "kept": len(out_ann)})
    print(f"\n{len(out_ann)}/{len(ann)} routes kept -> {a.out}\n{ctx.revision_line()}")
    return 0 if out_ann else 1


if __name__ == "__main__":
    raise SystemExit(main())
