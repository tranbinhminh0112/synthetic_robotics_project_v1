#!/usr/bin/env python
"""Stage 2 step 4: check whether the generated video kept the real geometry.

Cosmos re-renders a clip; ViPE then re-estimates the camera trajectory from that
generated video. If the generation drifted, invented parallax, or changed the
apparent scale of the room, the re-estimated trajectory will not match the
simulator's own poses, and the clip is not usable as training data no matter how
good it looks.

Two things this is careful about:

* **Gauge freedom.** A monocular trajectory is only defined up to a similarity
  transform, so the two are aligned with Umeyama -- rotation, translation and
  scale -- before any error is read. Comparing raw coordinates would measure the
  choice of world origin, not the geometry.
* **Pose convention.** ViPE's source saves `trajectory.matrix()` without saying
  whether it is world-from-camera or camera-from-world. Both are tried and the
  better fit is reported, so the convention is decided by the data.

    envs/vln-base/bin/python stage2/qc_pose.py --config configs/stage2_qc_pose.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from g1_vln.common.provenance import RunContext, repo_root  # noqa: E402


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares similarity transform mapping src onto dst (Umeyama 1991).

    src, dst: (N, 3). Returns (R, t, s) with dst ~= s * R @ src + t.
    """
    assert src.shape == dst.shape and src.ndim == 2 and src.shape[1] == 3
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s_c, d_c = src - mu_s, dst - mu_d
    cov = (d_c.T @ s_c) / src.shape[0]
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_s = (s_c ** 2).sum() / src.shape[0]
        s = float((D * np.diag(S)).sum() / var_s) if var_s > 1e-12 else 1.0
    else:
        s = 1.0
    t = mu_d - s * R @ mu_s
    return R, t, s


def rotation_angle_deg(R: np.ndarray) -> float:
    c = (np.trace(R) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(c)))))


def relative_pose_error(gt: np.ndarray, est: np.ndarray, scale: float):
    """RPE between consecutive frames: translation (m) and rotation (deg)."""
    trans, rot = [], []
    for i in range(len(gt) - 1):
        dg = np.linalg.inv(gt[i]) @ gt[i + 1]
        de = np.linalg.inv(est[i]) @ est[i + 1]
        de = de.copy()
        de[:3, 3] *= scale
        err = np.linalg.inv(dg) @ de
        trans.append(float(np.linalg.norm(err[:3, 3])))
        rot.append(rotation_angle_deg(err[:3, :3]))
    return (float(np.sqrt(np.mean(np.square(trans)))) if trans else float("nan"),
            float(np.sqrt(np.mean(np.square(rot)))) if rot else float("nan"))


def compare(gt_T: np.ndarray, est_T: np.ndarray, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Align and score one trajectory pair, trying both pose conventions."""
    skip = int(cfg["skip_head_frames"])
    gt_T, est_T = gt_T[skip:], est_T[skip:]
    # The simulator logs MuJoCo camera frames (x right, y UP, looks along -z);
    # ViPE, like OpenCV, uses x right, y DOWN, looks along +z. Positions are
    # unaffected (so ATE never showed it), but relative motion is expressed in
    # the camera frame, and without this flip RPE compared a turn about +y with
    # one about -y (NOTES P-2.0-c).
    if cfg.get("gt_camera_convention", "mujoco") == "mujoco":
        gt_T = gt_T @ np.diag([1.0, -1.0, -1.0, 1.0])
    best: Optional[Dict[str, Any]] = None

    candidates = [("as_given", est_T)]
    if cfg.get("try_both_conventions", True):
        candidates.append(("inverted", np.stack([np.linalg.inv(T) for T in est_T])))

    for name, cand in candidates:
        R, t, s = umeyama(cand[:, :3, 3], gt_T[:, :3, 3],
                          with_scale=bool(cfg["estimate_scale"]))
        aligned = (s * (R @ cand[:, :3, 3].T).T) + t
        ate = float(np.sqrt(np.mean(np.sum((aligned - gt_T[:, :3, 3]) ** 2, axis=1))))
        rpe_t, rpe_r = relative_pose_error(gt_T, cand, s)
        result = {"convention": name, "ate_rmse_m": ate, "scale": s,
                  "rpe_trans_m": rpe_t, "rpe_rot_deg": rpe_r,
                  "frames": int(len(gt_T))}
        if best is None or ate < best["ate_rmse_m"]:
            best = result
    assert best is not None
    return best


def load_vipe_poses(vipe_dir: Path, clip_id: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """ViPE writes <out>/pose/<name>.npz with `data` (N,4,4) and `inds`."""
    for cand in (vipe_dir / clip_id / "pose", vipe_dir / "pose"):
        if not cand.is_dir():
            continue
        for p in sorted(cand.glob("*.npz")):
            if cand.parent.name == clip_id or p.stem == clip_id or p.stem.startswith(clip_id):
                z = np.load(p)
                return np.asarray(z["data"], dtype=float), np.asarray(z["inds"])
    return None


def parse_args(argv=None) -> argparse.Namespace:
    root = repo_root()
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path,
                   default=root / "configs" / "stage2_qc_pose.yaml")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--clips-dir", type=Path, default=None)
    p.add_argument("--vipe-dir", type=Path, default=None)
    p.add_argument("--out-manifest", type=Path, default=None)
    p.add_argument("--results-root", type=Path, default=root / "results")
    p.add_argument("--repo-root", type=Path, default=root)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else int(cfg["seed"])
    root = Path(args.repo_root)
    clips_dir = Path(args.clips_dir) if args.clips_dir else root / cfg["clips_dir"]
    vipe_dir = Path(args.vipe_dir) if args.vipe_dir else root / cfg["vipe_dir"]
    th = cfg["thresholds"]

    clips = sorted(p for p in clips_dir.glob("*") if (p / "poses.npz").is_file())
    rows: List[Dict[str, Any]] = []
    # Rejection accounting: every clip lands in exactly one bucket, including
    # the ones with no ViPE output at all.
    reasons: Dict[str, int] = {}

    for clip in clips:
        clip_id = clip.name
        gt = np.load(clip / "poses.npz")
        gt_T = np.asarray(gt["camera_T_world"], dtype=float)
        row: Dict[str, Any] = {"clip_id": clip_id, "gt_frames": int(len(gt_T))}

        loaded = load_vipe_poses(vipe_dir, clip_id)
        if loaded is None:
            row.update({"accepted": False, "reason": "no_vipe_output"})
            rows.append(row); reasons["no_vipe_output"] = reasons.get("no_vipe_output", 0) + 1
            continue

        est_T, inds = loaded
        inds = np.asarray(inds, dtype=int)
        keep = inds[(inds >= 0) & (inds < len(gt_T))]
        if len(keep) != len(inds):
            row["note"] = "some ViPE frame indices fall outside the clip"
        gt_match = gt_T[keep]
        est_match = est_T[: len(keep)]
        coverage = len(keep) / max(1, len(gt_T))
        row.update({"matched_frames": int(len(keep)), "coverage": round(coverage, 4)})

        if len(keep) < int(th["min_matched_frames"]) or coverage < float(th["min_coverage"]):
            row.update({"accepted": False, "reason": "too_few_matched_frames"})
            rows.append(row); reasons["too_few_matched_frames"] = reasons.get("too_few_matched_frames", 0) + 1
            continue

        m = compare(gt_match, est_match, cfg["alignment"])
        row.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()})

        lo, hi = th["scale_range"]
        failures = []
        if m["ate_rmse_m"] > float(th["max_ate_rmse_m"]):
            failures.append("ate")
        if m["rpe_trans_m"] > float(th["max_rpe_trans_m"]):
            failures.append("rpe_trans")
        if m["rpe_rot_deg"] > float(th["max_rpe_rot_deg"]):
            failures.append("rpe_rot")
        if not (float(lo) <= m["scale"] <= float(hi)):
            failures.append("scale")

        row["accepted"] = not failures
        row["reason"] = "accepted" if not failures else "+".join(failures)
        reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
        rows.append(row)

    accepted = [r for r in rows if r.get("accepted")]
    out_manifest = Path(args.out_manifest) if args.out_manifest else root / cfg["out_manifest"]
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    checks = {
        "clips_checked": len(rows) >= int(cfg["gate"]["min_clips_checked"]),
        "rejection_accounting_complete": sum(reasons.values()) == len(rows),
        "manifest_written": out_manifest.is_file(),
    }
    checks = {k: bool(v) for k, v in checks.items()}
    passed = all(checks.values())

    ctx = RunContext.open(results_root=args.results_root, subdir=cfg["results_subdir"],
                          seed=seed, config=cfg, config_path=args.config, root=root,
                          extra={"clips_dir": str(clips_dir), "vipe_dir": str(vipe_dir),
                                 "clips": len(rows), "accepted": len(accepted)})
    ctx.write_json("pose_qc.json", {"gate_passed": passed, "checks": checks,
                                    "reasons": reasons, "clips": rows})

    rate = (len(accepted) / len(rows) * 100.0) if rows else 0.0
    lines = ["# Stage 2 step 4 — generated video vs real geometry", "",
             ctx.revision_line(), f"run: `{ctx.run_dir.name}`  seed: {seed}",
             f"**{len(accepted)}/{len(rows)} clips accepted ({rate:.0f}%)**", "",
             "Trajectories are aligned with Umeyama (rotation, translation and "
             "scale) before any error is read: a monocular trajectory is only "
             "defined up to a similarity transform.", "",
             "| clip | frames | conv | ATE RMSE | RPE trans | RPE rot | scale | verdict |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "ate_rmse_m" in r:
            lines.append(
                f"| {r['clip_id']} | {r.get('matched_frames','-')} | "
                f"{r.get('convention','-')} | {r['ate_rmse_m']:.3f} m | "
                f"{r['rpe_trans_m']:.3f} m | {r['rpe_rot_deg']:.2f}° | "
                f"{r['scale']:.3f} | {r['reason']} |")
        else:
            lines.append(f"| {r['clip_id']} | - | - | - | - | - | - | {r['reason']} |")
    lines += ["", "## Rejection accounting", "", "| reason | clips |", "|---|---|"]
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v} |")
    lines += ["", "| check | result |", "|---|---|"]
    for k, v in checks.items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
    ctx.write_text("report.md", "\n".join(lines) + "\n")

    print(f"{len(accepted)}/{len(rows)} clip được chấp nhận ({rate:.0f}%)")
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<28} {v}")
    print()
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"\nGATE: {'PASSED' if passed else 'FAILED'}")
    print(f"manifest: {out_manifest}")
    print(f"results: {ctx.run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
