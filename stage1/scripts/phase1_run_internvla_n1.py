#!/usr/bin/env python3
"""Phase 1 step 2: one InternVLA-N1 dual-system decision per case, with checks and overlays.

Run in the internnav-vln env after phase1_render_frames.py. Cases (viewpoint +
instruction) come from stage1/configs/phase1_cases.yaml. Writes a timestamped run
directory with results.jsonl, summary.json, report.md, overlays/ and agent_debug/.
The flow and every output field are described in stage1/PHASE1.md.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from g1_vln.stage1_benchmark.internvla_n1 import DEFAULT_MODEL, InternVLAN1DualSystem  # noqa: E402
from g1_vln.stage1_benchmark.phase1 import (  # noqa: E402
    DEFAULT_CASES, Viewpoint, analyse, load_cases, summarize, write_report)
from g1_vln.stage1_benchmark.visualize import draw_overlay  # noqa: E402

DEFAULT_OUT = ROOT / "stage1/results/phase1_internvla_n1"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--only", nargs="*", help="run only these case ids")
    parser.add_argument("--attention", choices=["flash_attention_2", "sdpa"], default="flash_attention_2")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    frames_dir, cases = load_cases(args.cases, args.only)
    if not cases:
        parser.error("no cases selected")
    missing = sorted({c["frame"] for c in cases if not (frames_dir / c["frame"] / "meta.json").is_file()})
    if missing:
        parser.error(f"viewpoints not rendered yet: {missing}; run stage1/scripts/phase1_render_frames.py")

    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    (run_dir / "overlays").mkdir(parents=True)

    t0 = time.monotonic()
    policy = InternVLAN1DualSystem(args.model, args.device, args.attention, debug_root=run_dir / "agent_debug")
    print(f"Model loaded in {time.monotonic() - t0:.1f}s")

    records = []
    with open(run_dir / "results.jsonl", "w") as jsonl:
        for case in cases:
            viewpoint = Viewpoint.load(frames_dir / case["frame"])
            policy.reset(debug_dir=run_dir / "agent_debug" / case["id"])
            decision = policy.decide(
                case["instruction"],
                forward=viewpoint.frame("forward"),
                look_down=lambda: viewpoint.frame("look_down"),
                K=viewpoint.camera("forward").K,
            )
            record = analyse(case, viewpoint, decision)
            draw_overlay(record, viewpoint, run_dir / "overlays" / f"{case['id']}.png")
            jsonl.write(json.dumps(record) + "\n")
            jsonl.flush()
            records.append(record)

            answers = " -> ".join(repr(c["text"]) for c in record["s2_calls"])
            detail = (f"goal {tuple(record['pixel_goal_uv'])} end {record['trajectory_end_xy']}"
                      if record["outcome"] == "pixel_goal" else str(record["actions"]))
            print(f"[{case['id']}] {answers} => {record['outcome']}: {detail}")

    summary = summarize(records)
    summary.update({"model": str(Path(args.model).resolve()), "attention": args.attention,
                    "cases_file": str(Path(args.cases).resolve()), "frames_dir": str(frames_dir)})
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_report(records, summary, run_dir)
    print(json.dumps(summary, indent=2))
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
