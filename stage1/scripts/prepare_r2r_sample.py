#!/usr/bin/env python3
"""Create a small, single-scene R2R VLN-CE sample for StreamVLN evaluation."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, help="R2R split JSON or JSON.GZ")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--scene-id", help="Optional exact Habitat scene_id")
    parser.add_argument("--scene-root", type=Path, required=True,
                        help="Matterport3D scene_datasets root (contains mp3d/<scan>/<scan>.glb)")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    opener = gzip.open if args.input.suffix == ".gz" else open
    with opener(args.input, "rt", encoding="utf-8") as stream:
        source = json.load(stream)
    episodes = source.get("episodes", [])
    if not episodes:
        raise SystemExit(f"No episodes found in {args.input}")

    grouped = defaultdict(list)
    for episode in episodes:
        grouped[episode["scene_id"]].append(episode)

    candidates = [args.scene_id] if args.scene_id else sorted(
        grouped, key=lambda scene: (-len(grouped[scene]), scene)
    )
    selected_scene = None
    selected = None
    missing_scenes = []
    for scene_id in candidates:
        if scene_id not in grouped:
            continue
        scene_path = args.scene_root / scene_id
        if not scene_path.is_file():
            missing_scenes.append(str(scene_path))
            continue
        selected_scene = scene_id
        selected = grouped[scene_id][:args.episodes]
        break

    if selected is None:
        if args.scene_id and args.scene_id not in grouped:
            raise SystemExit(f"Scene ID {args.scene_id!r} does not occur in {args.input}")
        raise SystemExit(
            "No R2R sample scene has a matching local GLB. Download the licensed Matterport3D "
            "scene(s) referenced by val_unseen, or pass --scene-id for a scene you have.\n"
            + "\n".join(missing_scenes[:8])
        )

    result = dict(source)
    result["episodes"] = selected
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", encoding="utf-8") as stream:
        json.dump(result, stream)
    print(f"Wrote {len(selected)} episodes for {selected_scene} to {args.output}")
    print(f"Scene file: {args.scene_root / selected_scene}")


if __name__ == "__main__":
    main()
