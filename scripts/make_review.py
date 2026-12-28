#!/usr/bin/env python
"""Build a local page for watching what the robot actually did.

Numbers say an episode failed; only the video says how. This lays the four
policies side by side on the SAME episode, with that episode's instruction, its
metrics and its failure label, so a failure can be read rather than inferred.

Writes results/review.html (open it in a browser; it points at the mp4 files
already on disk, nothing is copied or uploaded) and results/episodes.csv.

    envs/vln-base/bin/python scripts/make_review.py
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from g1_vln.common.provenance import git_revision, repo_root  # noqa: E402

CSS = """
:root{--bg:#0f1115;--card:#171a21;--line:#272b35;--fg:#e6e8ee;--dim:#9aa3b2;
--ok:#3fb950;--bad:#f85149;--warn:#d29922;--accent:#58a6ff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{padding:24px 20px 8px;max-width:1500px;margin:0 auto}
h1{font-size:22px;margin:0 0 6px}
.sub{color:var(--dim);font-size:13px}
main{max-width:1500px;margin:0 auto;padding:12px 20px 80px}
.ep{background:var(--card);border:1px solid var(--line);border-radius:12px;
margin:18px 0;overflow:hidden}
.ep>summary{cursor:pointer;padding:14px 18px;list-style:none;display:flex;
gap:14px;align-items:baseline;flex-wrap:wrap}
.ep>summary::-webkit-details-marker{display:none}
.eid{font-weight:650;font-size:15px}
.instr{color:var(--dim);font-style:italic;flex:1 1 420px;min-width:260px}
.chips{display:flex;gap:6px;flex-wrap:wrap}
.chip{font-size:11px;padding:2px 8px;border-radius:999px;border:1px solid var(--line);
color:var(--dim);white-space:nowrap}
.chip.ok{color:var(--ok);border-color:#1c3b24}
.chip.bad{color:var(--bad);border-color:#4a2024}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));
gap:14px;padding:0 18px 18px}
.cell{border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#0b0d11}
.cell h3{margin:0;padding:9px 12px;font-size:13px;border-bottom:1px solid var(--line);
display:flex;justify-content:space-between;align-items:center;gap:8px}
video{width:100%;display:block;background:#000}
.m{padding:9px 12px;font-size:12px;color:var(--dim);
display:grid;grid-template-columns:repeat(2,1fr);gap:2px 12px}
.m b{color:var(--fg);font-weight:600}
.missing{padding:28px 12px;color:var(--dim);text-align:center;font-size:12px}
table.sum{border-collapse:collapse;width:100%;margin:10px 0 4px}
table.sum th,table.sum td{border:1px solid var(--line);padding:7px 10px;
text-align:left;font-size:13px}
table.sum th{background:#1b1f27;color:var(--dim);font-weight:600}
code{background:#1b1f27;padding:1px 5px;border-radius:4px;font-size:12px}
a{color:var(--accent)}
.note{background:#171a21;border:1px solid var(--line);border-left:3px solid var(--warn);
border-radius:8px;padding:12px 16px;margin:14px 0;color:var(--dim);font-size:13px}
@media (max-width:640px){.grid{grid-template-columns:1fr;padding:0 12px 14px}
main,header{padding-left:12px;padding-right:12px}}
"""


def load_results(bench_dir: Path, models: List[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for model in models:
        d = bench_dir / model
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            out.setdefault(r["episode_id"], {})[model] = r
    return out


def chip(text: str, kind: str = "") -> str:
    return f'<span class="chip {kind}">{html.escape(text)}</span>'


def cell(model: str, r: Dict[str, Any] | None, rel_root: Path, labels) -> str:
    if r is None:
        return (f'<div class="cell"><h3>{html.escape(model)}</h3>'
                '<div class="missing">no run</div></div>')
    ok = bool(r["success"])
    verdict = ("<span style='color:var(--ok)'>success</span>" if ok
               else f"<span style='color:var(--bad)'>{html.escape(r['termination'])}</span>")
    video = r.get("video")
    if video:
        try:
            src = Path(video).resolve().relative_to(rel_root)
        except ValueError:
            src = Path(video)
        player = f'<video controls preload="metadata" src="{html.escape(str(src))}"></video>'
    else:
        player = '<div class="missing">no video</div>'
    lab = labels.get((model, r["episode_id"]), {})
    auto = lab.get("automatic_label", "" if ok else "-")
    lat = (r.get("latency") or {}).get("latency_mean_s")
    return f"""<div class="cell"><h3><span>{html.escape(model)}</span>{verdict}</h3>
{player}
<div class="m">
<div>NE <b>{r['navigation_error_m']:.2f} m</b></div>
<div>SPL <b>{r['spl']:.3f}</b></div>
<div>path <b>{r['path_length_m']:.1f} m</b> / opt {r['optimal_length_m']:.1f}</div>
<div>steps <b>{r['steps']}</b></div>
<div>collisions <b>{r['collision_events']}</b></div>
<div>tilt max <b>{r['max_tilt_deg']:.1f}°</b></div>
<div>inference <b>{'-' if lat is None else f'{lat:.3f} s'}</b></div>
<div>label <b>{html.escape(str(auto))}</b></div>
</div></div>"""


def main(argv=None) -> int:
    root = repo_root()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=root / "configs" / "benchmark.yaml")
    p.add_argument("--manifest", type=Path,
                   default=root / "episodes" / "manifest_test.jsonl")
    p.add_argument("--models", nargs="+",
                   default=["oracle", "internvla", "streamvln", "ticvla"])
    p.add_argument("--results-root", type=Path, default=root / "results")
    p.add_argument("--out", type=Path, default=root / "results" / "review.html")
    p.add_argument("--csv", type=Path, default=root / "results" / "episodes.csv")
    args = p.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    bench = args.results_root / cfg["benchmark_subdir"]
    episodes = [json.loads(l) for l in
                args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    results = load_results(bench, args.models)

    labels: Dict[Any, Dict[str, str]] = {}
    lab_csv = args.results_root / "failure_labels.csv"
    if lab_csv.is_file():
        with lab_csv.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                labels[(row["model"], row["episode_id"])] = row

    rel_root = args.out.parent.resolve()
    rev = git_revision(root)

    # One flat CSV of everything, for spreadsheet work.
    fields = ["model", "episode_id", "layout_id", "success", "spl",
              "navigation_error_m", "path_length_m", "optimal_length_m", "steps",
              "collision_events", "fell", "max_tilt_deg", "termination",
              "latency_mean_s", "automatic_label", "instruction", "video"]
    with args.csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for ep in episodes:
            for model in args.models:
                r = results.get(ep["episode_id"], {}).get(model)
                if r is None:
                    continue
                lab = labels.get((model, ep["episode_id"]), {})
                w.writerow({
                    "model": model, "episode_id": r["episode_id"],
                    "layout_id": ep["layout_id"], "success": int(bool(r["success"])),
                    "spl": round(r["spl"], 4),
                    "navigation_error_m": round(r["navigation_error_m"], 3),
                    "path_length_m": round(r["path_length_m"], 3),
                    "optimal_length_m": round(r["optimal_length_m"], 3),
                    "steps": r["steps"], "collision_events": r["collision_events"],
                    "fell": int(bool(r["fell"])),
                    "max_tilt_deg": round(r["max_tilt_deg"], 2),
                    "termination": r["termination"],
                    "latency_mean_s": (r.get("latency") or {}).get("latency_mean_s"),
                    "automatic_label": lab.get("automatic_label", ""),
                    "instruction": r.get("instruction", ""),
                    "video": r.get("video", ""),
                })

    blocks = []
    for ep in episodes:
        per = results.get(ep["episode_id"], {})
        chips = [chip(ep["layout_id"]),
                 chip(f"optimal {ep['reference_path']['optimal_length_m']:.1f} m"),
                 chip(f"goal: {ep['goal']['target_name']}")]
        for model in args.models:
            r = per.get(model)
            if r is None:
                continue
            chips.append(chip(f"{model}: {'success' if r['success'] else r['termination']}",
                              "ok" if r["success"] else "bad"))
        cells = "\n".join(cell(m, per.get(m), rel_root, labels) for m in args.models)
        blocks.append(f"""<details class="ep" open>
<summary><span class="eid">{html.escape(ep['episode_id'])}</span>
<span class="instr">“{html.escape(ep['instruction'])}”</span>
<span class="chips">{''.join(chips)}</span></summary>
<div class="grid">{cells}</div></details>""")

    summary_rows = []
    for model in args.models:
        rs = [results[e["episode_id"]][model] for e in episodes
              if model in results.get(e["episode_id"], {})]
        if not rs:
            continue
        n = len(rs)
        sr = sum(bool(r["success"]) for r in rs) / n
        spl = sum(r["spl"] for r in rs) / n
        ne = sum(r["navigation_error_m"] for r in rs) / n
        col = sum(r["collision_events"] for r in rs) / n
        summary_rows.append(
            f"<tr><td><b>{html.escape(model)}</b></td><td>{sr * 100:.0f}%</td>"
            f"<td>{spl:.3f}</td><td>{ne:.2f} m</td><td>{col:.1f}</td><td>{n}</td></tr>")

    doc = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stage 1 Review</title><style>{CSS}</style></head><body>
<header>
<h1>Stage 1 — xem lại từng episode</h1>
<div class="sub">Bốn policy trên cùng một episode. Oracle là mốc trên: nó được
đưa thẳng đường A*, nên nó đi được nghĩa là tầng đi bộ không phải vấn đề.</div>
<div class="sub">commit <code>{html.escape(str(rev.get('commit_short')))}</code> ·
locomotion <code>{html.escape(str(Path(cfg.get('locomotion_checkpoint', '')).name))}</code> ·
{len(episodes)} episode</div>
<table class="sum"><tr><th>policy</th><th>SR</th><th>SPL</th><th>NE trung bình</th>
<th>va chạm/ep</th><th>n</th></tr>{''.join(summary_rows)}</table>
<div class="note"><b>Cách đọc:</b> mở từng episode, xem oracle trước để biết
đường đi đúng trông thế nào, rồi so với ba model. Nhãn <code>stuck</code> nghĩa
là robot ngừng tiến triển; <code>wrong_stop</code> nghĩa là model <i>chủ động</i>
báo đã tới nơi nhưng ở sai chỗ — hai thứ rất khác nhau.</div>
</header>
<main>{''.join(blocks)}</main></body></html>"""

    args.out.write_text(doc, encoding="utf-8")
    print(f"trang xem lại : {args.out}")
    print(f"bảng CSV      : {args.csv}")
    print(f"mở bằng       : xdg-open '{args.out}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
