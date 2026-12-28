#!/usr/bin/env python3
"""Phase 1 step 1: render forward + look-down RGB-D viewpoints from Habitat test scenes.

Run in the internnav-habitat env. The camera matches InternNav's VLN-CE evaluation
(640x480, hfov 79, 1.25 m high; look-down = 30 deg). For every scene the script
samples navigable points and headings, keeps the most open views (far median depth,
few near pixels) that are at least --min-separation apart, and writes per viewpoint:

  <out>/<scene>_<NN>/rgb.png, depth.npy           forward view
  <out>/<scene>_<NN>/rgb_down.png, depth_down.npy look-down view
  <out>/<scene>_<NN>/meta.json                    camera, pose, view statistics
  <out>/frames.json                               list of all meta.json entries

Depth is z-depth in meters (float32, clipped to [0, 10] like the eval depth sensor).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from g1_vln.common.camera import INTERNNAV_LOOK_DOWN_DEG, INTERNNAV_VLNCE_CAMERA  # noqa: E402

SCENE_DIR = ROOT / "data/raw/stage1/eval/scene_datasets/habitat-test-scenes/scene_datasets/habitat-test-scenes"
DEFAULT_OUT = ROOT / "data/processed/stage1/phase1_frames"
MAX_DEPTH_M = 10.0
CAMERA = INTERNNAV_VLNCE_CAMERA


def make_sim(scene_path: Path):
    import habitat_sim

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = str(scene_path)
    sim_cfg.gpu_device_id = 0
    specs = []
    for suffix, pitch_deg in (("", 0.0), ("_down", INTERNNAV_LOOK_DOWN_DEG)):
        for kind, sensor_type in (("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH)):
            spec = habitat_sim.CameraSensorSpec()
            spec.uuid = kind + suffix
            spec.sensor_type = sensor_type
            spec.resolution = [CAMERA.height, CAMERA.width]
            spec.position = [0.0, CAMERA.height_m, 0.0]
            spec.orientation = [-math.radians(pitch_deg), 0.0, 0.0]  # negative x-rotation tilts down
            spec.hfov = CAMERA.hfov_deg
            specs.append(spec)
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = specs
    return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))


def observe(sim, position, yaw):
    import habitat_sim
    from habitat_sim.utils.common import quat_from_angle_axis

    state = habitat_sim.AgentState()
    state.position = np.asarray(position, dtype=np.float32)
    state.rotation = quat_from_angle_axis(yaw, np.array([0.0, 1.0, 0.0]))
    sim.get_agent(0).set_state(state)
    return sim.get_sensor_observations()


def view_stats(depth):
    """Openness score: median depth of the central region, penalised by near (<0.5 m) pixels."""
    h, w = depth.shape
    median = float(np.median(depth[h // 4: 3 * h // 4, w // 4: 3 * w // 4]))
    near = float((depth < 0.5).mean())
    return median * (1.0 - near), median, near


def pick_viewpoints(sim, rng, args, count):
    candidates = []
    for _ in range(args.candidates):
        position = np.asarray(sim.pathfinder.get_random_navigable_point()).tolist()
        for yaw in rng.uniform(0, 2 * math.pi) + np.arange(args.yaws) * 2 * math.pi / args.yaws:
            score, median, near = view_stats(observe(sim, position, yaw)["depth"])
            if median >= args.min_median_depth:
                candidates.append({"score": score, "position": position, "yaw_rad": float(yaw % (2 * math.pi)),
                                   "view_median_depth_m": median, "view_near_fraction": near})
    candidates.sort(key=lambda c: -c["score"])
    kept = []
    for cand in candidates:
        if all(np.linalg.norm(np.subtract(cand["position"], k["position"])) >= args.min_separation for k in kept):
            kept.append(cand)
            if len(kept) == count:
                break
    return kept


def save_viewpoint(sim, scene, scene_path, index, view, out_dir, seed):
    frame_id = f"{scene}_{index:02d}"
    frame_dir = out_dir / frame_id
    frame_dir.mkdir(parents=True, exist_ok=True)
    obs = observe(sim, view["position"], view["yaw_rad"])
    for suffix in ("", "_down"):
        Image.fromarray(obs["rgb" + suffix][..., :3]).save(frame_dir / f"rgb{suffix}.png")
        np.save(frame_dir / f"depth{suffix}.npy", np.clip(obs["depth" + suffix], 0.0, MAX_DEPTH_M).astype(np.float32))
    meta = {
        "frame_id": frame_id,
        "scene": scene,
        "scene_path": str(scene_path.relative_to(ROOT)),
        "position": view["position"],
        "yaw_rad": view["yaw_rad"],
        "camera": CAMERA.to_json(),
        "look_down_deg": INTERNNAV_LOOK_DOWN_DEG,
        "depth_units": "meters",
        "view_median_depth_m": view["view_median_depth_m"],
        "view_near_fraction": view["view_near_fraction"],
        "seed": seed,
    }
    (frame_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", nargs="+", default=["apartment_1:4", "van-gogh-room:2", "skokloster-castle:2"],
                        help="scene[:number_of_viewpoints] (default: %(default)s)")
    parser.add_argument("--candidates", type=int, default=60, help="random navigable points tried per scene")
    parser.add_argument("--yaws", type=int, default=12, help="headings tried per point")
    parser.add_argument("--min-separation", type=float, default=1.5, help="meters between kept viewpoints")
    parser.add_argument("--min-median-depth", type=float, default=2.0, help="reject views closer than this (m)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for item in args.scenes:
        scene, _, count = item.partition(":")
        count = int(count or 4)
        scene_path = SCENE_DIR / f"{scene}.glb"
        if not scene_path.is_file():
            raise SystemExit(f"Scene not found: {scene_path}")
        sim = make_sim(scene_path)
        sim.pathfinder.seed(args.seed)
        views = pick_viewpoints(sim, np.random.default_rng(args.seed), args, count)
        if len(views) < count:
            print(f"[warn] {scene}: only {len(views)}/{count} open viewpoints found")
        for index, view in enumerate(views):
            meta = save_viewpoint(sim, scene, scene_path, index, view, args.output_dir, args.seed)
            manifest.append(meta)
            print(f"{meta['frame_id']}: median depth {view['view_median_depth_m']:.2f} m, "
                  f"near {view['view_near_fraction']:.1%}, position {np.round(view['position'], 2).tolist()}")
        sim.close()

    (args.output_dir / "frames.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {len(manifest)} viewpoints to {args.output_dir}")


if __name__ == "__main__":
    main()
