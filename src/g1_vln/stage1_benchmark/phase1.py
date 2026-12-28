"""Phase 1: single-decision checks of InternVLA-N1 on rendered RGB-D viewpoints.

Pure analysis code (numpy/PIL/yaml); the model wrapper lives in internvla_n1.py.
See stage1/PHASE1.md for the flow and every output field.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from g1_vln.common.camera import PinholeCamera, angle_diff_deg, heading_deg
from g1_vln.stage1_benchmark.internvla_n1 import Decision, action_names

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CASES = ROOT / "stage1/configs/phase1_cases.yaml"


# ----------------------------------------------------------------------------- inputs

@dataclass
class Viewpoint:
    """One rendered viewpoint written by stage1/scripts/phase1_render_frames.py."""
    path: Path
    meta: dict

    @classmethod
    def load(cls, path: Path) -> "Viewpoint":
        return cls(path, json.loads((path / "meta.json").read_text()))

    def frame(self, view: str) -> tuple:
        suffix = "_down" if view == "look_down" else ""
        rgb = np.asarray(Image.open(self.path / f"rgb{suffix}.png").convert("RGB"))
        depth = np.load(self.path / f"depth{suffix}.npy").astype(np.float32)
        return rgb, depth

    def camera(self, view: str) -> PinholeCamera:
        c = self.meta["camera"]
        cam = PinholeCamera(c["width"], c["height"], c["hfov_deg"], c["height_m"])
        return cam.pitched(self.meta["look_down_deg"]) if view == "look_down" else cam


def load_cases(path: Path = DEFAULT_CASES, only=None) -> tuple:
    spec = yaml.safe_load(Path(path).read_text())
    frames_dir = (ROOT / spec["frames_dir"]).resolve()
    cases = [c for c in spec["cases"] if not only or c["id"] in only]
    return frames_dir, cases


# ----------------------------------------------------------------------------- analysis

def analyse(case: dict, viewpoint: Viewpoint, decision: Decision) -> dict:
    """Turn one decision into a JSON record with geometric consistency checks."""
    record = {
        "case_id": case["id"],
        "frame": case["frame"],
        "instruction": case["instruction"],
        "outcome": decision.outcome,
        "s2_calls": [vars(c) for c in decision.s2_calls],
    }
    if decision.outcome != "pixel_goal":
        record["actions"] = action_names(decision.actions)
        return record

    cam = viewpoint.camera(decision.goal_view)
    _, depth = viewpoint.frame(decision.goal_view)
    traj = decision.trajectory
    end = traj[-1]
    u, v = decision.pixel_goal_uv
    record.update({
        "goal_view": decision.goal_view,
        "pixel_goal_uv": [u, v],
        "trajectory_xy": np.round(traj, 4).tolist(),
        "trajectory_end_xy": np.round(end, 3).tolist(),
        "trajectory_len_m": float(np.linalg.norm(np.diff(traj, axis=0), axis=1).sum()),
        "trajectory_as_actions": action_names(decision.trajectory_as_actions),
        "s1_latency_s": decision.s1_latency_s,
        "s1_num_samples": int(decision.trajectory_samples.shape[0]),
        "s1_sample_end_spread_m": float(np.linalg.norm(
            decision.trajectory_samples[:, -1] - decision.trajectory_samples[:, -1].mean(0), axis=1).mean()),
        "pixel_goal_in_image": bool(0 <= u < cam.width and 0 <= v < cam.height),
    })
    if record["pixel_goal_in_image"]:
        goal_depth = float(depth[v, u])
        goal = cam.pixel_to_body(u, v, goal_depth)
        record.update({
            "goal_depth_m": goal_depth,
            "goal_body_xy": np.round(goal[:2], 3).tolist(),
            # S1 should head where S2 pointed: small heading error = consistent S2 -> S1 hand-off.
            "heading_error_deg": angle_diff_deg(heading_deg(goal[:2]), heading_deg(end)),
            "endpoint_gap_m": float(np.linalg.norm(goal[:2] - end)),
        })
    # Regression check for the pixel convention: reading "a b" as (row, col) instead must fit worse.
    if 0 <= v < cam.width and 0 <= u < cam.height:
        swapped = cam.pixel_to_body(v, u, float(depth[u, v]))
        record["heading_error_swapped_deg"] = angle_diff_deg(heading_deg(swapped[:2]), heading_deg(end))
    return record


def summarize(records: list) -> dict:
    outcomes = {}
    for r in records:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    goal = [r for r in records if r["outcome"] == "pixel_goal"]
    s2 = [c["latency_s"] for r in records for c in r["s2_calls"]]
    summary = {
        "num_cases": len(records),
        "outcomes": outcomes,
        "pixel_goal_rate": len(goal) / max(len(records), 1),
        "s2_latency_s": {"mean": float(np.mean(s2)), "p95": float(np.percentile(s2, 95))} if s2 else None,
    }
    if goal:
        def median(key):
            values = [r[key] for r in goal if key in r]
            return float(np.median(values)) if values else None

        summary.update({
            "s1_latency_s_mean": float(np.mean([r["s1_latency_s"] for r in goal])),
            "trajectory_len_m_mean": float(np.mean([r["trajectory_len_m"] for r in goal])),
            "trajectories_finite": bool(all(np.isfinite(r["trajectory_xy"]).all() for r in goal)),
            "pixel_goal_in_image_rate": float(np.mean([r["pixel_goal_in_image"] for r in goal])),
            "heading_error_deg_median": median("heading_error_deg"),
            "heading_error_swapped_deg_median": median("heading_error_swapped_deg"),
            "endpoint_gap_m_median": median("endpoint_gap_m"),
        })
    return summary


def write_report(records: list, summary: dict, run_dir: Path) -> None:
    lines = [
        "# Phase 1 — InternVLA-N1 single-decision results", "",
        f"Run `{run_dir.name}` · generated by `stage1/scripts/phase1_run_internvla_n1.py` · "
        "field definitions in `stage1/PHASE1.md`.", "",
        "## Summary", "", "```json", json.dumps(summary, indent=2), "```", "",
        "## Cases", "",
        "| Case | Instruction | S2 answer(s) | Outcome | Pixel goal (u, v) | Traj end (x fwd, y left) m | Heading err |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in records:
        s2 = " → ".join(f"`{c['text']}`" for c in r["s2_calls"])
        if r["outcome"] == "pixel_goal":
            uv, end = tuple(r["pixel_goal_uv"]), r["trajectory_end_xy"]
            err = f"{r['heading_error_deg']:.1f}°" if "heading_error_deg" in r else "–"
        else:
            uv, end, err = "–", ", ".join(r["actions"]) or "–", "–"
        lines.append(f"| {r['case_id']} | {r['instruction']} | {s2} | {r['outcome']} | {uv} | {end} | {err} |")
    lines += ["", "Overlays: `overlays/<case>.png` — forward view · pixel-goal view with the S1 plan · top-down plan."]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
