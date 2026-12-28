#!/usr/bin/env python
"""Format study, G1 benchmark step A1: is the oracle good enough to benchmark on?

Reads the per-episode results benchmark/run_benchmark.py wrote for the oracle in
the replica, and reports what has to hold before any model is run there:
  * SR at the VLN-CE distance (3 m, the runner's) and at Stage 1's 2 m, SPL;
  * how episodes ended (stop / stuck / max_steps / fell), collisions, falls;
  * stability: the 300 episodes are 100 paths x 3 instructions, and the oracle
    ignores the instruction, so the three runs of one path should end alike --
    disagreement measures how repeatable the G1 stack is;
  * a map of the replica with every failed run's trajectory over its path.
Writes report.json, failures.png and walkable.jsonl (episodes whose path the
oracle completed in all three runs: the set to benchmark models on).

    stage1/envs/streamvln-blackwell/bin/python fmt_study/oracle_report.py \
        --results data/fmt_study/g1_eval/oracle_r025_la08/fmt_study/g1_bench/oracle \
        --manifest data/fmt_study/g1_eval/manifest_test300.jsonl
"""
from __future__ import annotations

import argparse, collections, json, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def replica_frame(scene_glb, radius=0.1):
    """Navmesh bounds that build_replica.py rasterised occupancy.png from."""
    import habitat_sim
    sc = habitat_sim.SimulatorConfiguration(); sc.scene_id = str(scene_glb)
    ag = habitat_sim.agent.AgentConfiguration(); ag.sensor_specifications = []
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sc, [ag])); pf = sim.pathfinder
    nm = habitat_sim.NavMeshSettings(); nm.set_defaults(); nm.agent_radius = radius
    sim.recompute_navmesh(pf, nm, include_static_objects=False)
    lo, _ = pf.get_bounds(); sim.close()
    return float(lo[0]), float(lo[2])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True, help="folder of <episode_id>.json")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--replica", type=Path, default=ROOT / "data/fmt_study/replica/zsNo4HB9uLZ")
    p.add_argument("--scene-glb", type=Path, default=ROOT / "data/mp3d/scene_datasets/mp3d/zsNo4HB9uLZ/zsNo4HB9uLZ.glb")
    p.add_argument("--out", type=Path, default=None, help="default: <results>/../oracle_report")
    a = p.parse_args(argv)
    out = a.out or a.results.parent / "oracle_report"; out.mkdir(parents=True, exist_ok=True)
    man = {json.loads(l)["episode_id"]: json.loads(l) for l in a.manifest.read_text().splitlines() if l.strip()}
    res = {}
    for f in a.results.glob("*.json"):
        r = json.loads(f.read_text())
        if r.get("termination") != "error":
            res[r["episode_id"]] = r
    ids = sorted(set(man) & set(res), key=lambda k: int(k.rsplit("_", 1)[1]))
    succ3 = lambda r: bool(r["success"])
    succ2 = lambda r: r["termination"] == "stop" and r["navigation_error_m"] <= 2.0
    term = collections.Counter(res[k]["termination"] for k in ids)
    by_traj = collections.defaultdict(list)
    for k in ids:
        by_traj[man[k]["trajectory_id"]].append(k)
    agree = sum(len({succ3(res[k]) for k in v}) == 1 for v in by_traj.values())
    walk = [k for v in by_traj.values() if all(succ3(res[x]) for x in v) for k in v]
    rep = {
        "episodes": len(ids), "missing": len(set(man) - set(res)),
        "SR_3m": round(st.mean(succ3(res[k]) for k in ids), 3),
        "SR_2m": round(st.mean(succ2(res[k]) for k in ids), 3),
        "SPL": round(st.mean(res[k]["spl"] for k in ids), 3),
        "NE_m_mean": round(st.mean(res[k]["navigation_error_m"] for k in ids), 2),
        "terminations": dict(term),
        "collisions_per_episode": round(st.mean(res[k]["collision_events"] for k in ids), 2),
        "fell": sum(bool(res[k]["fell"]) for k in ids),
        "max_tilt_deg_max": round(max(res[k]["max_tilt_deg"] for k in ids), 1),
        "trajectories": len(by_traj),
        "trajectories_same_outcome_all_3": agree,
        "walkable_trajectories": len({man[k]["trajectory_id"] for k in walk}),
        "walkable_episodes": len(walk),
    }
    fails = [k for k in ids if not succ3(res[k])]
    rep["failed"] = [{"episode_id": k, "trajectory_id": man[k]["trajectory_id"], "termination": res[k]["termination"],
                      "ne_m": round(res[k]["navigation_error_m"], 2), "path_m": round(res[k]["path_length_m"], 2),
                      "min_wall_clearance_m": round(res[k]["min_wall_clearance_m"], 3)} for k in fails]
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    (out / "walkable.jsonl").write_text("".join(json.dumps(man[k]) + "\n" for k in sorted(walk, key=lambda k: int(k.rsplit("_", 1)[1]))))

    from PIL import Image, ImageDraw
    x0, z0 = replica_frame(a.scene_glb)
    im = Image.open(a.replica / "occupancy.png").convert("RGB"); W, H = im.size; K = 3
    im = im.resize((W * K, H * K), Image.NEAREST); d = ImageDraw.Draw(im)
    px = lambda q: (((q[0] - x0) / 0.05) * K, (H - 1 - ((-q[1] - z0) / 0.05)) * K)
    for k in fails:
        d.line([px(w) for w in man[k]["reference_path"]["waypoints_xy"]], fill=(0, 90, 255), width=3)
        d.line([px(t) for t in res[k]["trajectory_xy"]], fill=(220, 0, 0), width=3)
        gx, gy = px(man[k]["goal"]["position_xy"]); d.ellipse([gx - 7, gy - 7, gx + 7, gy + 7], outline=(0, 150, 0), width=3)
    im.save(out / "failures.png")
    print(json.dumps({k: v for k, v in rep.items() if k != "failed"}, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
