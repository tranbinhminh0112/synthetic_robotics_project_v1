#!/usr/bin/env python
"""Step 1.4: navigation episodes with ground truth from the simulator.

Ground truth here means geometry and search, never a model: the occupancy grid
is rasterised from the compiled MuJoCo model of the layout, and the reference
route is A* on that grid. Start/goal pairs that the straight line already
solves are rejected, so an episode tests navigation rather than heading-holding.

Writes episodes/manifest_<split>.jsonl, a SHA256 beside the test manifest, and
one plot per layout with its routes drawn on the map.

    envs/vln-base/bin/python episodes/generate_episodes.py --config configs/episodes.yaml --seed 0
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from g1_vln.common.provenance import RunContext, repo_root  # noqa: E402

import mujoco  # noqa: E402

# 8-connected moves and their step costs.
_MOVES = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
          (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),
          (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]


class OccupancyGrid:
  """Binary grid of walkable cells, inflated by the robot radius."""

  def __init__(self, free: np.ndarray, origin: Tuple[float, float], res: float):
    self.free = free              # [rows (y), cols (x)], True = walkable
    self.origin = origin          # world (x, y) of cell (0, 0) centre
    self.res = res

  @property
  def shape(self) -> Tuple[int, int]:
    return self.free.shape

  def world_to_cell(self, x: float, y: float) -> Tuple[int, int]:
    return (int(round((y - self.origin[1]) / self.res)),
            int(round((x - self.origin[0]) / self.res)))

  def cell_to_world(self, r: int, c: int) -> Tuple[float, float]:
    return (self.origin[0] + c * self.res, self.origin[1] + r * self.res)

  def is_free(self, r: int, c: int) -> bool:
    rows, cols = self.free.shape
    return 0 <= r < rows and 0 <= c < cols and bool(self.free[r, c])


def build_occupancy(office_xml: Path, cfg: Dict[str, Any]) -> OccupancyGrid:
  """Rasterise the layout's box geoms from the COMPILED model.

  Reading the compiled model rather than the XML text means the grid cannot
  drift from what the simulator actually loads.
  """
  res = float(cfg["resolution_m"])
  inflate = float(cfg["robot_radius_m"])
  margin = float(cfg["margin_m"])

  model = mujoco.MjModel.from_xml_path(str(office_xml))
  boxes = []
  for gid in range(model.ngeom):
    if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_BOX:
      continue
    pos = model.geom_pos[gid]
    size = model.geom_size[gid]
    boxes.append((float(pos[0]), float(pos[1]), float(size[0]), float(size[1])))
  if not boxes:
    raise ValueError(f"No box geoms in {office_xml}")

  xs0 = min(b[0] - b[2] for b in boxes) - margin
  xs1 = max(b[0] + b[2] for b in boxes) + margin
  ys0 = min(b[1] - b[3] for b in boxes) - margin
  ys1 = max(b[1] + b[3] for b in boxes) + margin

  cols = int(math.ceil((xs1 - xs0) / res)) + 1
  rows = int(math.ceil((ys1 - ys0) / res)) + 1
  xs = xs0 + np.arange(cols) * res
  ys = ys0 + np.arange(rows) * res
  gx, gy = np.meshgrid(xs, ys)

  blocked = np.zeros((rows, cols), dtype=bool)
  for cx, cy, hx, hy in boxes:
    blocked |= ((np.abs(gx - cx) <= hx + inflate)
                & (np.abs(gy - cy) <= hy + inflate))
  return OccupancyGrid(~blocked, (xs0, ys0), res)


def astar(grid: OccupancyGrid, start: Tuple[int, int],
          goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
  """Shortest 8-connected path between two cells, or None if unreachable."""
  if not grid.is_free(*start) or not grid.is_free(*goal):
    return None

  def h(a: Tuple[int, int]) -> float:
    dr, dc = abs(a[0] - goal[0]), abs(a[1] - goal[1])
    # Octile distance: exact for 8-connected moves, so A* stays admissible.
    return (max(dr, dc) - min(dr, dc)) + math.sqrt(2) * min(dr, dc)

  open_heap = [(h(start), 0.0, start)]
  came: Dict[Tuple[int, int], Tuple[int, int]] = {}
  best = {start: 0.0}
  while open_heap:
    _, g, cur = heapq.heappop(open_heap)
    if cur == goal:
      path = [cur]
      while path[-1] in came:
        path.append(came[path[-1]])
      return path[::-1]
    if g > best.get(cur, math.inf):
      continue
    for dr, dc, cost in _MOVES:
      nxt = (cur[0] + dr, cur[1] + dc)
      if not grid.is_free(*nxt):
        continue
      if dr and dc:  # no corner cutting through a diagonal gap
        if not (grid.is_free(cur[0] + dr, cur[1]) and grid.is_free(cur[0], cur[1] + dc)):
          continue
      ng = g + cost
      if ng < best.get(nxt, math.inf):
        best[nxt] = ng
        came[nxt] = cur
        heapq.heappush(open_heap, (ng + h(nxt), ng, nxt))
  return None


def simplify(points: Sequence[Tuple[float, float]], tol: float) -> List[Tuple[float, float]]:
  """Ramer-Douglas-Peucker, so a waypoint list is readable rather than per-cell."""
  if len(points) < 3:
    return list(points)
  a, b = np.array(points[0]), np.array(points[-1])
  ab = b - a
  norm = float(np.linalg.norm(ab))
  if norm < 1e-9:
    d = [float(np.linalg.norm(np.array(p) - a)) for p in points]
  else:
    d = [float(abs(np.cross(ab, np.array(p) - a)) / norm) for p in points]
  i = int(np.argmax(d))
  if d[i] <= tol:
    return [points[0], points[-1]]
  return simplify(points[:i + 1], tol)[:-1] + simplify(points[i:], tol)


def path_length(points: Sequence[Tuple[float, float]]) -> float:
  return float(sum(math.dist(a, b) for a, b in zip(points, points[1:])))


def line_of_sight(grid: OccupancyGrid, a: Tuple[int, int], b: Tuple[int, int]) -> bool:
  """True when every cell on the segment a-b is walkable (sampled at half a cell)."""
  (r0, c0), (r1, c1) = a, b
  n = int(max(abs(r1 - r0), abs(c1 - c0)) * 2) + 1
  f = np.linspace(0.0, 1.0, n + 1)
  r = np.rint(r0 + (r1 - r0) * f).astype(int)
  c = np.rint(c0 + (c1 - c0) * f).astype(int)
  rows, cols = grid.free.shape
  if r.min() < 0 or c.min() < 0 or r.max() >= rows or c.max() >= cols:
    return False
  return bool(grid.free[r, c].all())


def string_pull(grid: OccupancyGrid, cells: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
  """Greedy any-angle shortcut of a grid path: from each kept cell, advance
  while the next cell is still in line of sight. Removes the up-to-8 % detour
  an 8-connected path takes on diagonals."""
  out = [cells[0]]
  i, j = 0, 1
  while j < len(cells):
    if j + 1 < len(cells) and line_of_sight(grid, cells[i], cells[j + 1]):
      j += 1
      continue
    out.append(cells[j])
    i, j = j, j + 1
  return out


def geodesic_length(grid: OccupancyGrid, start_xy: Tuple[float, float],
                    goal_xy: Tuple[float, float]) -> Optional[float]:
  """Shortest walkable distance, the l in SPL (Anderson et al. 2018)."""
  s = nearest_free(grid, *start_xy)
  g = nearest_free(grid, *goal_xy)
  if s is None or g is None:
    return None
  cells = astar(grid, s, g)
  if cells is None:
    return None
  return path_length([grid.cell_to_world(*c) for c in string_pull(grid, cells)])


def goal_candidates(labels: Dict[str, Any], cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
  """Named places a goal can sit: room centres and spots beside furniture."""
  kinds = set(cfg["goal_kinds"])
  out: List[Dict[str, Any]] = []
  if "room" in kinds:
    for r in labels["rooms"]:
      out.append({"kind": "room", "name": r["name"], "room": r["name"],
                  "xy": tuple(r["center"])})
  if "object" in kinds:
    unique_only = bool(cfg.get("unique_object_type_in_room", True))
    counts: Dict[Tuple[str, str], int] = {}
    for o in labels["objects"]:
      counts[(o["room"], o["type"])] = counts.get((o["room"], o["type"]), 0) + 1
    for o in labels["objects"]:
      # "stop next to the desk" names nothing when the room has two desks that
      # can be further apart than the success radius.
      if unique_only and counts[(o["room"], o["type"])] > 1:
        continue
      out.append({"kind": "object", "name": o["name"], "room": o["room"],
                  "object_type": o["type"], "xy": (o["pos"][0], o["pos"][1])})
  return out


def nearest_free(grid: OccupancyGrid, x: float, y: float,
                 max_radius_m: float = 2.0) -> Optional[Tuple[int, int]]:
  """Closest walkable cell to a world point, for goals that sit inside furniture."""
  r0, c0 = grid.world_to_cell(x, y)
  if grid.is_free(r0, c0):
    return (r0, c0)
  max_cells = int(math.ceil(max_radius_m / grid.res))
  for rad in range(1, max_cells + 1):
    for dr in range(-rad, rad + 1):
      for dc in (-rad, rad) if abs(dr) != rad else range(-rad, rad + 1):
        if grid.is_free(r0 + dr, c0 + dc):
          return (r0 + dr, c0 + dc)
  return None


def room_of(labels: Dict[str, Any], x: float, y: float) -> Optional[str]:
  for r in labels["rooms"]:
    if (r["x_range"][0] <= x <= r["x_range"][1]
        and r["y_range"][0] <= y <= r["y_range"][1]):
      return r["name"]
  corridor = labels["corridor"]
  if (corridor["x_range"][0] <= x <= corridor["x_range"][1]
      and corridor["y_range"][0] <= y <= corridor["y_range"][1]):
    return "corridor"
  return None


def instruction_template(goal: Dict[str, Any], start_room: Optional[str]) -> str:
  """A first draft only. These are meant to be rewritten by hand."""
  if goal["kind"] == "room":
    body = f"go to the {goal['name'].replace('_', ' ')} and stop inside it"
  else:
    kind = goal.get("object_type", "object")
    room = (goal.get("room") or "room").replace("_", " ")
    body = f"go into the {room} and stop next to the {kind}"
  if start_room in (None, "corridor"):
    return f"Walk along the corridor, then {body}."
  return f"Leave the {start_room.replace('_', ' ')}, follow the corridor, then {body}."


def make_episodes(layout_dir: Path, labels: Dict[str, Any], grid: OccupancyGrid,
                  n: int, split: str, seed: int, cfg: Dict[str, Any],
                  geo_grid: Optional[OccupancyGrid] = None) -> List[Dict[str, Any]]:
  s = cfg["sampling"]
  rng = random.Random(seed)
  free_cells = np.argwhere(grid.free)
  candidates = goal_candidates(labels, s)
  episodes: List[Dict[str, Any]] = []
  used_goals: List[Tuple[str, str]] = []

  for _ in range(int(s["attempts"])):
    if len(episodes) >= n:
      break
    goal = candidates[rng.randrange(len(candidates))]
    goal_cell = nearest_free(grid, *goal["xy"])
    if goal_cell is None:
      continue
    r, c = free_cells[rng.randrange(len(free_cells))]
    start_cell = (int(r), int(c))
    sx, sy = grid.cell_to_world(*start_cell)
    start_room = room_of(labels, sx, sy)

    if s.get("min_start_goal_room_difference", True):
      if start_room is not None and start_room == goal.get("room"):
        continue

    cells = astar(grid, start_cell, goal_cell)
    if cells is None:
      continue
    pts = [grid.cell_to_world(*cell) for cell in cells]
    length = path_length(pts)
    if not (float(s["min_path_length_m"]) <= length <= float(s["max_path_length_m"])):
      continue
    straight = math.dist(pts[0], pts[-1])
    tortuosity = length / straight if straight > 1e-6 else math.inf
    if tortuosity < float(s["min_tortuosity"]):
      continue

    key = (goal["kind"], goal["name"])
    # Each goal may be reused a bounded number of times, from different starts.
    # The old rule ("reuse only once EVERY candidate is used") stalled for good
    # as soon as one candidate was infeasible.
    if used_goals.count(key) >= int(s.get("max_episodes_per_goal", 2)):
      continue
    geo = geodesic_length(geo_grid or grid, pts[0], grid.cell_to_world(*goal_cell))
    if geo is None:
      continue
    used_goals.append(key)

    waypoints = simplify(pts, tol=0.10)
    yaw = math.atan2(waypoints[1][1] - waypoints[0][1],
                     waypoints[1][0] - waypoints[0][0]) if len(waypoints) > 1 else 0.0
    gx, gy = grid.cell_to_world(*goal_cell)
    idx = len(episodes)
    episodes.append({
      "episode_id": f"{labels['layout_id']}_ep{idx}",
      "layout_id": labels["layout_id"],
      "layout_dir": str(layout_dir.relative_to(_REPO)),
      "split": split,
      "seed": seed,
      "episode_index": idx,
      "start": {"position_xy": [round(pts[0][0], 4), round(pts[0][1], 4)],
                "yaw_rad": round(yaw, 6), "room": start_room},
      "goal": {"position_xy": [round(gx, 4), round(gy, 4)],
               "success_radius_m": float(s["goal_radius_m"]),
               "target_kind": goal["kind"], "target_name": goal["name"],
               "target_room": goal.get("room"),
               "target_object_type": goal.get("object_type")},
      "reference_path": {
        "waypoints_xy": [[round(x, 4), round(y, 4)] for x, y in waypoints],
        "optimal_length_m": round(length, 4),
        "straight_line_m": round(straight, 4),
        "tortuosity": round(tortuosity, 4),
        "planner": "astar_8connected",
        # SPL's l. Any-angle shortest path on a grid inflated only by the
        # collision-proxy clearance: the 8-connected route above, inflated
        # for the oracle's comfort, overstated it by 4-10 % (NOTES P-1.11-c).
        "geodesic_length_m": round(geo, 4),
        "geodesic_inflation_m": float(cfg["occupancy"]["geodesic_inflation_m"]),
        "grid_resolution_m": grid.res,
        "robot_inflation_m": float(cfg["occupancy"]["robot_radius_m"]),
      },
      "instruction": instruction_template(goal, start_room),
      "instruction_source": "template",
    })
  return episodes


def plot_episodes(labels: Dict[str, Any], episodes: List[Dict[str, Any]],
                  grid: OccupancyGrid, path: Path, plot_cfg: Dict[str, Any]) -> None:
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.patches as mpatches
  import matplotlib.pyplot as plt

  fig, ax = plt.subplots(figsize=tuple(plot_cfg["figsize"]))
  extent = (grid.origin[0] - grid.res / 2,
            grid.origin[0] + grid.shape[1] * grid.res - grid.res / 2,
            grid.origin[1] - grid.res / 2,
            grid.origin[1] + grid.shape[0] * grid.res - grid.res / 2)
  ax.imshow(grid.free, origin="lower", extent=extent, cmap="Greys_r",
            alpha=0.35, interpolation="nearest")
  for box in labels["boxes"]:
    cx, cy, _ = box["center"]
    hx, hy, _ = box["half"]
    ax.add_patch(mpatches.Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy,
                                    facecolor="0.55", edgecolor="0.25",
                                    linewidth=0.3, zorder=2))
  colors = plt.get_cmap("tab10")
  for i, ep in enumerate(episodes):
    w = np.array(ep["reference_path"]["waypoints_xy"])
    col = colors(i % 10)
    ax.plot(w[:, 0], w[:, 1], "-", color=col, linewidth=2.0, zorder=4,
            label=f"ep{ep['episode_index']} -> {ep['goal']['target_name']} "
                  f"({ep['reference_path']['optimal_length_m']:.1f} m)")
    ax.plot(*w[0], marker="o", color=col, markersize=7, zorder=5)
    ax.plot(*w[-1], marker="*", color=col, markersize=14, zorder=5)
  ax.set_aspect("equal")
  ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
  ax.set_title(f"{labels['layout_id']} — {len(episodes)} episodes, "
               f"A* on a {grid.res:.2f} m grid inflated by "
               f"{episodes[0]['reference_path']['robot_inflation_m']:.2f} m"
               if episodes else labels["layout_id"])
  ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
  fig.tight_layout()
  fig.savefig(path, dpi=int(plot_cfg["dpi"]))
  plt.close(fig)


_INSTRUCTIONS_HEADER = """\
# Step 1.4 - instructions for the frozen test episodes.
#
# Generated from the layout labels as a first draft. Edit the text by hand,
# then re-run with --freeze to rewrite the manifest and its SHA256:
#
#   envs/vln-base/bin/python episodes/generate_episodes.py --freeze
#
# This file is the source of truth for instructions: once it exists, the
# generator reads it instead of regenerating templates, so hand edits survive.
# Keys are episode ids; the comment above each one is context, not data.
"""


def load_or_init_instructions(path: Path, rows: List[Dict[str, Any]]) -> Dict[str, str]:
  """Read hand-edited instructions, or write a first draft if none exists."""
  if path.is_file():
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(k): str(v) for k, v in data.items()}

  lines = [_INSTRUCTIONS_HEADER]
  for e in rows:
    g = e["goal"]
    target = (f"{g['target_object_type']} in {g['target_room']}"
              if g["target_kind"] == "object" else g["target_name"])
    lines.append(
      f"# {e['episode_id']}: start in {e['start']['room'] or 'open space'} "
      f"at ({e['start']['position_xy'][0]:.1f}, {e['start']['position_xy'][1]:.1f}), "
      f"goal = {target}, optimal {e['reference_path']['optimal_length_m']:.1f} m"
    )
    text = e["instruction"].replace('"', "'")
    lines.append(f'{e["episode_id"]}: "{text}"')
    lines.append("")
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return {e["episode_id"]: e["instruction"] for e in rows}


def sha256_of(path: Path) -> str:
  h = hashlib.sha256()
  h.update(path.read_bytes())
  return h.hexdigest()


def parse_args(argv=None) -> argparse.Namespace:
  root = repo_root()
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--config", type=Path, default=root / "configs" / "episodes.yaml")
  p.add_argument("--seed", type=int, default=None)
  p.add_argument("--out-dir", type=Path, default=None)
  p.add_argument("--results-root", type=Path, default=root / "results")
  p.add_argument("--repo-root", type=Path, default=root)
  p.add_argument("--freeze", action="store_true",
                 help="(re)write the test manifest's .sha256 after you have "
                      "edited the instructions")
  return p.parse_args(argv)


def main(argv=None) -> int:
  args = parse_args(argv)
  cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
  seed = args.seed if args.seed is not None else int(cfg["seed"])
  root = Path(args.repo_root)
  out_dir = Path(args.out_dir) if args.out_dir else root / cfg["out_dir"]
  layouts_dir = root / cfg["layouts_dir"]
  (out_dir / "plots").mkdir(parents=True, exist_ok=True)

  per_split = cfg["episodes_per_layout"]
  summaries: List[Dict[str, Any]] = []
  manifests: Dict[str, List[Dict[str, Any]]] = {}

  for split, layout_ids in cfg["split"].items():
    rows: List[Dict[str, Any]] = []
    for li, layout_id in enumerate(layout_ids):
      layout_dir = layouts_dir / layout_id
      labels = json.loads((layout_dir / "labels.json").read_text(encoding="utf-8"))
      grid = build_occupancy(layout_dir / "office.xml", cfg["occupancy"])
      geo_occ = dict(cfg["occupancy"])
      geo_occ["robot_radius_m"] = float(cfg["occupancy"]["geodesic_inflation_m"])
      geo_grid = build_occupancy(layout_dir / "office.xml", geo_occ)
      # Layout-specific seed so adding a layout does not reshuffle the others.
      layout_seed = seed * 1000 + li + (0 if split == "train" else 500)
      eps = make_episodes(layout_dir, labels, grid, int(per_split.get(split, 0)),
                          split, layout_seed, cfg, geo_grid=geo_grid)
      rows.extend(eps)
      if eps:
        plot_episodes(labels, eps, grid,
                      out_dir / "plots" / f"{layout_id}_{split}.png", cfg["plot"])
      free_frac = float(grid.free.mean())
      summaries.append({
        "layout_id": layout_id, "split": split, "episodes": len(eps),
        "requested": int(per_split.get(split, 0)),
        "grid_shape": list(grid.shape), "grid_free_fraction": free_frac,
        "lengths_m": [e["reference_path"]["optimal_length_m"] for e in eps],
        "tortuosity": [e["reference_path"]["tortuosity"] for e in eps],
      })
      print(f"{layout_id:<15} {split:<6} {len(eps)}/{per_split.get(split, 0)} episodes  "
            f"grid {grid.shape[0]}x{grid.shape[1]} ({free_frac * 100:.1f}% free)  "
            f"lengths "
            + ", ".join(f"{e['reference_path']['optimal_length_m']:.1f}" for e in eps))
    manifests[split] = rows

  # Instructions for the test split live in their own file so they can be edited
  # by hand without touching the manifest (and its hash) directly.
  instr_path = out_dir / "instructions_test.yaml"
  instructions = load_or_init_instructions(instr_path, manifests.get("test", []))
  missing, extra = [], sorted(set(instructions) - {e["episode_id"]
                                                   for e in manifests.get("test", [])})
  for e in manifests.get("test", []):
    if e["episode_id"] in instructions:
      if instructions[e["episode_id"]] != e["instruction"]:
        e["instruction_source"] = "hand_edited"
      e["instruction"] = instructions[e["episode_id"]]
    else:
      missing.append(e["episode_id"])
  if missing:
    print(f"  [warn] no instruction in {instr_path.name} for: {', '.join(missing)}")
  if extra:
    print(f"  [warn] {instr_path.name} has ids not in the manifest: {', '.join(extra)}")

  written = {}
  for split, rows in manifests.items():
    if not rows:
      continue
    path = out_dir / f"manifest_{split}.jsonl"
    with path.open("w", encoding="utf-8") as fh:
      for row in rows:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    written[split] = {"path": str(path.relative_to(root)), "count": len(rows),
                      "sha256": sha256_of(path)}

  test_manifest = out_dir / "manifest_test.jsonl"
  hash_path = out_dir / "manifest_test.sha256"
  frozen = False
  if test_manifest.is_file():
    digest = sha256_of(test_manifest)
    if args.freeze or not hash_path.is_file():
      hash_path.write_text(f"{digest}  manifest_test.jsonl\n", encoding="utf-8")
      frozen = True

  g = cfg["gate"]
  test_rows = manifests.get("test", [])
  checks = {
    "test_episode_count": len(test_rows) == int(g["test_episode_count"]),
    "all_have_reference_path": all(
      len(e["reference_path"]["waypoints_xy"]) >= 2 for e in test_rows),
    "lengths_in_band": all(
      float(cfg["sampling"]["min_path_length_m"])
      <= e["reference_path"]["optimal_length_m"]
      <= float(cfg["sampling"]["max_path_length_m"]) for e in test_rows),
    "not_straight_lines": all(
      e["reference_path"]["tortuosity"] >= float(cfg["sampling"]["min_tortuosity"])
      for e in test_rows),
    "all_have_instructions": (
      all(bool(e["instruction"]) for e in test_rows) and not missing
      if g.get("require_instructions", True) else True),
    "test_layouts_disjoint_from_train": not (
      set(cfg["split"]["test"]) & set(cfg["split"]["train"])),
  }
  checks = {k: bool(v) for k, v in checks.items()}
  passed = all(checks.values())

  ctx = RunContext.open(results_root=args.results_root, subdir=cfg["results_subdir"],
                        seed=seed, config=cfg, config_path=args.config, root=root,
                        extra={"out_dir": str(out_dir), "manifests": written,
                               "froze_hash": frozen})
  report = {"gate_passed": passed, "checks": checks, "manifests": written,
            "instructions_file": str(instr_path.relative_to(root)),
            "instructions_missing": missing, "instructions_extra": extra,
            "layouts": summaries,
            "test_instructions": [
              {"episode_id": e["episode_id"], "instruction": e["instruction"],
               "source": e["instruction_source"]} for e in test_rows]}
  ctx.write_json("episodes_report.json", report)

  lines = ["# Step 1.4 — episodes and the frozen test set", "", ctx.revision_line(),
           f"run: `{ctx.run_dir.name}`  seed: {seed}", ""]
  for split, info in written.items():
    lines.append(f"- `{info['path']}` — {info['count']} episodes, "
                 f"sha256 `{info['sha256']}`")
  lines += ["", "| episode | layout | goal | optimal | tortuosity | instruction |",
            "|---|---|---|---|---|---|"]
  for e in test_rows:
    lines.append(
      f"| {e['episode_id']} | {e['layout_id']} | {e['goal']['target_name']} | "
      f"{e['reference_path']['optimal_length_m']:.2f} m | "
      f"{e['reference_path']['tortuosity']:.2f} | {e['instruction']} |")
  lines += ["", "| check | result |", "|---|---|"]
  for name, ok in checks.items():
    lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} |")
  ctx.write_text("report.md", "\n".join(lines) + "\n")

  print()
  for split, info in written.items():
    print(f"  {info['path']}  {info['count']} episodes  sha256 {info['sha256'][:16]}...")
  if frozen:
    print(f"  froze {hash_path.relative_to(root)}")
  print()
  for name, ok in checks.items():
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
  print()
  print(f"GATE: {'PASSED' if passed else 'FAILED'}")
  print(f"results: {ctx.run_dir}")
  print(ctx.revision_line())
  return 0 if passed else 1


if __name__ == "__main__":
  raise SystemExit(main())
