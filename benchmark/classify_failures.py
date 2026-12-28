#!/usr/bin/env python
"""Step 1.9: label why episodes failed.

Five labels are decided from the logs. Two are not, and no amount of telemetry
would decide them: whether the model misunderstood the instruction, and whether
it misread what it saw. Those need a person watching the video, so this writes
a CSV with one row per failure, the automatic label already filled in, and two
empty columns to complete.

    envs/vln-base/bin/python benchmark/classify_failures.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from g1_vln.common.provenance import RunContext, repo_root  # noqa: E402

# Order matters: the first matching label wins, most physical first. A robot
# that fell is labelled "fell" even if it was also deviating, because the fall
# is what ended the episode.
AUTOMATIC_LABELS = ("fell", "reached_not_stopped", "stuck", "high_collision",
                    "off_route", "wrong_stop", "timeout")
MANUAL_LABELS = ("instruction_not_followed", "perception_error")


def point_to_polyline_m(point: Sequence[float],
                        line: Sequence[Sequence[float]]) -> float:
    """Shortest distance from a point to a polyline."""
    best = float("inf")
    for a, b in zip(line, line[1:]):
        ax, ay, bx, by = a[0], a[1], b[0], b[1]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        if L2 < 1e-12:
            best = min(best, math.dist(point, (ax, ay)))
            continue
        u = max(0.0, min(1.0, ((point[0] - ax) * dx + (point[1] - ay) * dy) / L2))
        best = min(best, math.dist(point, (ax + u * dx, ay + u * dy)))
    return best


def classify(result: Dict[str, Any], episode: Dict[str, Any],
             thresholds: Dict[str, Any], success_radius_m: float
             ) -> Tuple[Optional[str], Dict[str, Any]]:
    """Return (label, evidence) for a failed episode, or (None, evidence)."""
    route = episode["reference_path"]["waypoints_xy"]
    traj = result.get("trajectory_xy") or []
    deviation = max((point_to_polyline_m(p, route) for p in traj), default=0.0)
    goal = episode["goal"]["position_xy"]
    closest = min((math.dist(p, goal) for p in traj), default=float("nan"))
    evidence = {
        "termination": result["termination"],
        "navigation_error_m": round(float(result["navigation_error_m"]), 3),
        "collision_events": int(result["collision_events"]),
        "max_route_deviation_m": round(deviation, 3),
        "closest_to_goal_m": round(closest, 3),
        "steps": int(result["steps"]),
        "path_length_m": round(float(result["path_length_m"]), 3),
        "optimal_length_m": round(float(result["optimal_length_m"]), 3),
    }
    if result["success"]:
        return None, evidence

    if result.get("fell"):
        return "fell", evidence
    # Was inside the success radius at some point but never called STOP there:
    # a recognition-of-arrival failure, not a navigation one. Without this it
    # hides under stuck / timeout / wrong_stop.
    if closest <= success_radius_m:
        return "reached_not_stopped", evidence
    if result["termination"] == "stuck":
        return "stuck", evidence
    if result["collision_events"] >= int(thresholds["high_collision_rate"]):
        return "high_collision", evidence
    if deviation > float(thresholds["path_deviation_m"]):
        return "off_route", evidence
    if (result["termination"] == "stop"
            and result["navigation_error_m"] > success_radius_m):
        return "wrong_stop", evidence
    if result["termination"] == "max_steps":
        return "timeout", evidence
    return result["termination"] or "other", evidence


def parse_args(argv=None) -> argparse.Namespace:
    root = repo_root()
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=root / "configs" / "benchmark.yaml")
    p.add_argument("--manifest", type=Path,
                   default=root / "episodes" / "manifest_test.jsonl")
    p.add_argument("--models", nargs="+",
                   default=["oracle", "internvla", "streamvln", "ticvla"])
    p.add_argument("--results-root", type=Path, default=root / "results")
    p.add_argument("--csv", type=Path, default=root / "results" / "failure_labels.csv")
    p.add_argument("--out", type=Path,
                   default=root / "results" / "failure_taxonomy.md")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repo-root", type=Path, default=root)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    root = Path(args.repo_root)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    thresholds = cfg["failures"]
    success_radius = float(cfg["metrics"]["success_radius_m"])
    results_dir = args.results_root / cfg["benchmark_subdir"]
    episodes = {json.loads(l)["episode_id"]: json.loads(l) for l in
                args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()}

    # Keep any manual labels already filled in rather than overwriting them.
    existing: Dict[Tuple[str, str], Dict[str, str]] = {}
    if args.csv.is_file():
        with args.csv.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                existing[(row["model"], row["episode_id"])] = row

    rows: List[Dict[str, Any]] = []
    counts: Dict[str, Dict[str, int]] = {}
    for model in args.models:
        d = results_dir / model
        if not d.is_dir():
            continue
        counts[model] = {}
        for path in sorted(d.glob("*.json")):
            res = json.loads(path.read_text(encoding="utf-8"))
            ep = episodes.get(res["episode_id"])
            if ep is None:
                continue
            label, evidence = classify(res, ep, thresholds, success_radius)
            if label is None:
                counts[model]["success"] = counts[model].get("success", 0) + 1
                continue
            counts[model][label] = counts[model].get(label, 0) + 1
            prev = existing.get((model, res["episode_id"]), {})
            rows.append({
                "model": model,
                "episode_id": res["episode_id"],
                "automatic_label": label,
                "instruction_not_followed": prev.get("instruction_not_followed", ""),
                "perception_error": prev.get("perception_error", ""),
                "notes": prev.get("notes", ""),
                "instruction": res.get("instruction", ""),
                "video": res.get("video") or "",
                **evidence,
            })

    fieldnames = ["model", "episode_id", "automatic_label",
                  "instruction_not_followed", "perception_error", "notes",
                  "termination", "navigation_error_m", "collision_events",
                  "max_route_deviation_m", "steps", "path_length_m",
                  "optimal_length_m", "instruction", "video"]
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    labels = sorted({k for c in counts.values() for k in c})
    lines = ["# Stage 1 — failure taxonomy", "",
             "Five labels are decided from the logs. Two cannot be: whether the "
             "model misunderstood the instruction, and whether it misread what "
             "it saw. Those are left blank in "
             f"`{args.csv.relative_to(root)}` for a person to fill in after "
             "watching the videos.", "",
             "| policy | " + " | ".join(labels) + " |",
             "|---" * (len(labels) + 1) + "|"]
    for model in args.models:
        if model not in counts:
            continue
        lines.append(f"| {model} | " + " | ".join(
            str(counts[model].get(k, 0)) for k in labels) + " |")

    lines += ["", "## How the automatic labels are decided", "",
              "First match wins, physical causes first, because a fall is what "
              "ended the episode even if the robot was also off route.", "",
              "| label | rule |", "|---|---|",
              "| `fell` | mjlab's `fell_over` termination fired (base past 70°) |",
              f"| `reached_not_stopped` | was within {success_radius} m of the "
              "goal at some point but never called STOP there |",
              f"| `stuck` | moved under {thresholds['stuck_min_progress_m']} m in "
              f"{thresholds['stuck_window']} control steps |",
              f"| `high_collision` | at least {thresholds['high_collision_rate']} "
              "proximity-contact events |",
              f"| `off_route` | came more than {thresholds['path_deviation_m']} m "
              "from the A* route at some point |",
              f"| `wrong_stop` | signalled STOP further than {success_radius} m "
              "from the goal with none of the above |",
              "| `timeout` | ran out of steps with none of the above |", "",
              "## To fill in by hand", "",
              "| column | meaning |", "|---|---|",
              "| `instruction_not_followed` | the robot moved competently but to "
              "the wrong place: it did not do what the sentence asked |",
              "| `perception_error` | the robot acted on something it saw wrongly "
              "— a wall taken for a doorway, the named object not recognised |",
              "| `notes` | anything the two columns above do not capture |", "",
              "These two are not independent of the automatic label. An episode "
              "can be `off_route` *because* the instruction was misread; the "
              "automatic label says what happened, the manual columns say why.", ""]
    if rows:
        lines += ["## Failures to review", "",
                  "| policy | episode | automatic | NE (m) | deviation (m) | video |",
                  "|---|---|---|---|---|---|"]
        for r in rows:
            vid = Path(r["video"]).name if r["video"] else "-"
            lines.append(f"| {r['model']} | {r['episode_id']} | "
                         f"{r['automatic_label']} | {r['navigation_error_m']} | "
                         f"{r['max_route_deviation_m']} | {vid} |")

    ctx = RunContext.open(results_root=args.results_root, subdir=cfg["failures_subdir"],
                          seed=args.seed, config=cfg, config_path=args.config,
                          root=root, extra={"models": args.models,
                                            "failures": len(rows)})
    text = "\n".join(lines) + "\n"
    args.out.write_text(text, encoding="utf-8")
    ctx.write_text("failure_taxonomy.md", text)
    ctx.write_json("counts.json", counts)

    print(text)
    print(f"CSV for manual labelling: {args.csv}  ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
