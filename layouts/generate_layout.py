#!/usr/bin/env python
"""Step 1.2: generate office layouts for the G1 navigation benchmark.

One main corridor along +x with 3-5 rooms opening off either side through 1 m
doors, plus desks and cabinets inside the rooms. Everything is axis-aligned
boxes, which keeps the MJCF, the top-down map and a future occupancy grid the
same geometry rather than three descriptions that can drift apart.

Each layout emits three files:
  office.xml   MJCF, walls and furniture under one fixed body (no floor: the
               mjlab scene supplies the ground plane)
  map.png      labelled top-down map
  labels.json  room and object names with coordinates, plus the raw boxes

    envs/vln-base/bin/python layouts/generate_layout.py --config configs/layout_office.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from g1_vln.common.provenance import RunContext, repo_root  # noqa: E402

ROOM_NAME_POOL = (
  "meeting_room", "manager_office", "open_office", "kitchen", "storage_room",
  "copy_room", "lounge", "server_room", "lab_room", "reception",
)

# Colours are also what the top-down map and the robot camera see, so they are
# defined once here and reused by both.
PALETTE = {
  "wall": (0.82, 0.82, 0.80, 1.0),
  "desk": (0.60, 0.42, 0.26, 1.0),
  "cabinet": (0.30, 0.45, 0.62, 1.0),
}


@dataclass
class Box:
  """Axis-aligned box. `center` is the MuJoCo geom pos, `half` its size."""

  name: str
  kind: str  # wall | desk | cabinet
  center: Tuple[float, float, float]
  half: Tuple[float, float, float]
  room: Optional[str] = None

  def bounds_xy(self) -> Tuple[float, float, float, float]:
    cx, cy, _ = self.center
    hx, hy, _ = self.half
    return cx - hx, cx + hx, cy - hy, cy + hy


@dataclass
class Room:
  name: str
  room_id: str
  side: str                 # "left" (+y) or "right" (-y)
  x_range: Tuple[float, float]
  y_range: Tuple[float, float]
  door_center: Tuple[float, float]
  door_width: float

  @property
  def center(self) -> Tuple[float, float]:
    return (
      0.5 * (self.x_range[0] + self.x_range[1]),
      0.5 * (self.y_range[0] + self.y_range[1]),
    )


@dataclass
class Layout:
  layout_id: str
  seed: int
  corridor_length: float
  corridor_width: float
  wall_height: float
  wall_thickness: float
  rooms: List[Room] = field(default_factory=list)
  boxes: List[Box] = field(default_factory=list)

  def light_positions(self) -> List[Tuple[float, float]]:
    """One light every few metres down the corridor, plus one per room."""
    spacing = 4.0
    n = max(2, int(round(self.corridor_length / spacing)))
    out = [(self.corridor_length * (i + 0.5) / n, 0.0) for i in range(n)]
    out += [r.center for r in self.rooms]
    return out

  def walls(self) -> List[Box]:
    return [b for b in self.boxes if b.kind == "wall"]

  def furniture(self) -> List[Box]:
    return [b for b in self.boxes if b.kind != "wall"]


def _u(rng: random.Random, rng_range: Sequence[float]) -> float:
  return rng.uniform(float(rng_range[0]), float(rng_range[1]))


def _overlaps(a: Tuple[float, float, float, float],
              b: Tuple[float, float, float, float], margin: float = 0.0) -> bool:
  ax0, ax1, ay0, ay1 = a
  bx0, bx1, by0, by1 = b
  return not (
    ax1 + margin <= bx0 or bx1 + margin <= ax0
    or ay1 + margin <= by0 or by1 + margin <= ay0
  )


def plan_rooms(rng: random.Random, g: Dict[str, Any]) -> Tuple[float, List[Dict[str, Any]]]:
  """Pack rooms along both sides of the corridor, extending it if they do not fit."""
  n_rooms = rng.randint(int(g["num_rooms"][0]), int(g["num_rooms"][1]))
  corridor_length = _u(rng, g["corridor_length"])
  margin_end = 1.0  # keep the corridor ends clear so the robot has run-up room

  sides = []
  first = rng.choice(["left", "right"])
  for i in range(n_rooms):
    sides.append(first if i % 2 == 0 else ("right" if first == "left" else "left"))
  rng.shuffle(sides)

  cursors = {"left": margin_end, "right": margin_end}
  planned: List[Dict[str, Any]] = []
  for i, side in enumerate(sides):
    width = _u(rng, g["room_width"])
    depth = _u(rng, g["room_depth"])
    xa = cursors[side]
    xb = xa + width
    planned.append({"side": side, "x_range": (xa, xb), "depth": depth})
    cursors[side] = xb + _u(rng, g["room_gap"])

  needed = max(cursors.values()) + margin_end
  corridor_length = max(corridor_length, needed)

  # Packing starts at one end, so a corridor longer than the rooms need would
  # leave a dead tail. Spread the slack across the gaps on each side instead, so
  # rooms run the length of the corridor the way they do in a real floor plan.
  for side in ("left", "right"):
    on_side = [p for p in planned if p["side"] == side]
    if not on_side:
      continue
    slack = corridor_length - margin_end - on_side[-1]["x_range"][1]
    if slack <= 0.0:
      continue
    n = len(on_side)
    for i, p in enumerate(on_side):
      shift = slack * (i + 1) / (n + 1)
      xa, xb = p["x_range"]
      p["x_range"] = (xa + shift, xb + shift)

  return corridor_length, planned


def build_layout(seed: int, cfg: Dict[str, Any]) -> Layout:
  g = cfg["geometry"]
  rng = random.Random(seed)

  t = float(g["wall_thickness"])
  h = float(g["wall_height"])
  wc = float(g["corridor_width"])
  dw = float(g["door_width"])
  door_margin = float(g["door_margin"])
  hz = 0.5 * h
  cz = hz  # walls sit on the floor at z = 0

  corridor_length, planned = plan_rooms(rng, g)
  layout = Layout(
    layout_id=f"office_seed{seed}",
    seed=seed,
    corridor_length=corridor_length,
    corridor_width=wc,
    wall_height=h,
    wall_thickness=t,
  )

  names = list(ROOM_NAME_POOL)
  rng.shuffle(names)

  # --- rooms, doors, room walls -------------------------------------------------
  doors_by_side: Dict[str, List[Tuple[float, float]]] = {"left": [], "right": []}
  for i, p in enumerate(planned):
    side = p["side"]
    s = 1.0 if side == "left" else -1.0
    xa, xb = p["x_range"]
    depth = p["depth"]

    y_in0 = s * (0.5 * wc + t)                 # room interior, near the corridor
    y_in1 = s * (0.5 * wc + t + depth)         # room interior, far wall

    lo = xa + door_margin + 0.5 * dw
    hi = xb - door_margin - 0.5 * dw
    door_x = 0.5 * (lo + hi) if hi <= lo else rng.uniform(lo, hi)
    doors_by_side[side].append((door_x - 0.5 * dw, door_x + 0.5 * dw))

    room = Room(
      name=names[i % len(names)],
      room_id=f"room_{i}",
      side=side,
      x_range=(xa, xb),
      y_range=(min(y_in0, y_in1), max(y_in0, y_in1)),
      door_center=(door_x, s * (0.5 * wc + 0.5 * t)),
      door_width=dw,
    )
    layout.rooms.append(room)

    # Far wall, spanning the room plus both side walls.
    layout.boxes.append(Box(
      name=f"{room.room_id}_far_wall", kind="wall", room=room.name,
      center=(0.5 * (xa + xb), s * (0.5 * wc + t + depth + 0.5 * t), cz),
      half=(0.5 * (xb - xa) + t, 0.5 * t, hz),
    ))
    # Two side walls.
    for tag, x_at in (("x0", xa - 0.5 * t), ("x1", xb + 0.5 * t)):
      layout.boxes.append(Box(
        name=f"{room.room_id}_side_wall_{tag}", kind="wall", room=room.name,
        center=(x_at, s * (0.5 * wc + t + 0.5 * depth), cz),
        half=(0.5 * t, 0.5 * depth, hz),
      ))

  # --- corridor walls, split around the door openings ---------------------------
  for side, openings in doors_by_side.items():
    s = 1.0 if side == "left" else -1.0
    y_at = s * (0.5 * wc + 0.5 * t)
    spans = _split_span(-t, corridor_length + t, sorted(openings))
    for j, (x0, x1) in enumerate(spans):
      if x1 - x0 < 1e-6:
        continue
      layout.boxes.append(Box(
        name=f"corridor_wall_{side}_{j}", kind="wall",
        center=(0.5 * (x0 + x1), y_at, cz),
        half=(0.5 * (x1 - x0), 0.5 * t, hz),
      ))

  # --- corridor end walls -------------------------------------------------------
  for tag, x_at in (("start", -0.5 * t), ("end", corridor_length + 0.5 * t)):
    layout.boxes.append(Box(
      name=f"corridor_end_{tag}", kind="wall",
      center=(x_at, 0.0, cz),
      half=(0.5 * t, 0.5 * wc + t, hz),
    ))

  _place_furniture(rng, layout, cfg)
  return layout


def _split_span(x0: float, x1: float,
                openings: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
  """Return the parts of [x0, x1] left after removing the opening intervals."""
  spans = []
  cursor = x0
  for a, b in openings:
    if a > cursor:
      spans.append((cursor, a))
    cursor = max(cursor, b)
  if cursor < x1:
    spans.append((cursor, x1))
  return spans


def _place_furniture(rng: random.Random, layout: Layout, cfg: Dict[str, Any]) -> None:
  f = cfg["furniture"]
  wall_clear = float(f["wall_clearance"])
  door_clear = float(f["door_clearance"])
  attempts = int(f["placement_attempts"])

  for room in layout.rooms:
    placed: List[Tuple[float, float, float, float]] = []
    for kind in ("desk", "cabinet"):
      spec = f[kind]
      lo, hi = spec["per_room"]
      for k in range(rng.randint(int(lo), int(hi))):
        sx, sy, sz = (float(v) for v in spec["size"])
        for _ in range(attempts):
          # Half the time the piece is rotated a quarter turn; the generator
          # only needs axis-aligned boxes, so this is a swap, not a rotation.
          hx, hy = (0.5 * sx, 0.5 * sy) if rng.random() < 0.5 else (0.5 * sy, 0.5 * sx)
          x_lo = room.x_range[0] + hx + wall_clear
          x_hi = room.x_range[1] - hx - wall_clear
          y_lo = room.y_range[0] + hy + wall_clear
          y_hi = room.y_range[1] - hy - wall_clear
          if x_hi <= x_lo or y_hi <= y_lo:
            break
          cx = rng.uniform(x_lo, x_hi)
          cy = rng.uniform(y_lo, y_hi)
          if math.hypot(cx - room.door_center[0], cy - room.door_center[1]) < door_clear:
            continue
          bounds = (cx - hx, cx + hx, cy - hy, cy + hy)
          if any(_overlaps(bounds, p, margin=0.2) for p in placed):
            continue
          placed.append(bounds)
          layout.boxes.append(Box(
            name=f"{room.room_id}_{kind}_{k}", kind=kind, room=room.name,
            center=(cx, cy, 0.5 * sz), half=(hx, hy, 0.5 * sz),
          ))
          break


def write_mjcf(layout: Layout, path: Path) -> None:
  """Walls and furniture under one fixed body, so mjlab sees a
  'Fixed Non-articulated' entity -- the combination its Entity docstring lists
  for tables and walls. No floor geom: the scene's terrain provides it."""
  root = ET.Element("mujoco", {"model": layout.layout_id})
  ET.SubElement(root, "compiler", {"angle": "radian", "autolimits": "true"})

  asset = ET.SubElement(root, "asset")
  for name, rgba in PALETTE.items():
    ET.SubElement(asset, "material", {
      "name": f"{name}_mat",
      "rgba": " ".join(f"{v:.3f}" for v in rgba),
      "specular": "0.1", "shininess": "0.1",
    })

  world = ET.SubElement(root, "worldbody")

  # Ceiling lights. Without them the vertical walls render almost black from an
  # egocentric camera, and a VLN model cannot name a landmark it cannot see.
  # They are lights only -- no ceiling geom, so the top-down camera still works.
  for i, (lx, ly) in enumerate(layout.light_positions()):
    # Slanted, alternating left/right. A light pointing straight down meets a
    # vertical wall at grazing incidence and barely lights it, which is why the
    # first version of this left the walls almost black.
    sy = 0.45 if i % 2 == 0 else -0.45
    ET.SubElement(world, "light", {
      "name": f"office_light_{i}",
      "pos": f"{lx:.3f} {ly:.3f} {layout.wall_height - 0.1:.3f}",
      "dir": f"0.0 {sy:.2f} -0.89",
      "directional": "false",
      "diffuse": "0.7 0.7 0.67",
      "specular": "0.1 0.1 0.1",
      "attenuation": "1 0 0.01",
      "cutoff": "90",
      "exponent": "1",
      "castshadow": "false",
    })

  # Two wide directional lights so no surface is left unlit regardless of its
  # orientation; point lights alone leave far walls dark.
  for i, d in enumerate(("0.3 0.4 -0.87", "-0.3 -0.4 -0.87")):
    ET.SubElement(world, "light", {
      "name": f"office_fill_{i}", "directional": "true", "dir": d,
      "pos": f"{0.5 * layout.corridor_length:.3f} 0 {layout.wall_height + 2.0:.3f}",
      "diffuse": "0.32 0.32 0.31", "specular": "0 0 0", "castshadow": "false",
    })

  body = ET.SubElement(world, "body", {"name": "office", "pos": "0 0 0"})
  for box in layout.boxes:
    ET.SubElement(body, "geom", {
      "name": box.name,
      "type": "box",
      "size": " ".join(f"{v:.4f}" for v in box.half),
      "pos": " ".join(f"{v:.4f}" for v in box.center),
      "material": f"{box.kind}_mat",
      "contype": "1", "conaffinity": "1",
    })

  ET.indent(root, space="  ")
  path.write_text(ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")


def write_labels(layout: Layout, path: Path) -> None:
  payload = {
    "layout_id": layout.layout_id,
    "seed": layout.seed,
    "units": "meters",
    "frame": "MJCF world frame, z up, floor at z=0, corridor along +x",
    "corridor": {
      "length": layout.corridor_length,
      "width": layout.corridor_width,
      "x_range": [0.0, layout.corridor_length],
      "y_range": [-0.5 * layout.corridor_width, 0.5 * layout.corridor_width],
      "axis": "x",
    },
    "wall_height": layout.wall_height,
    "wall_thickness": layout.wall_thickness,
    "rooms": [
      {
        "name": r.name, "id": r.room_id, "side": r.side,
        "x_range": list(r.x_range), "y_range": list(r.y_range),
        "center": list(r.center),
        "door": {"center": list(r.door_center), "width": r.door_width},
      }
      for r in layout.rooms
    ],
    "objects": [
      {
        "name": b.name, "type": b.kind, "room": b.room,
        "pos": list(b.center), "half_extents": list(b.half),
      }
      for b in layout.furniture()
    ],
    # The raw boxes, so an occupancy grid or an A* map can be built from the
    # same numbers the MJCF uses instead of re-parsing XML.
    "boxes": [asdict(b) for b in layout.boxes],
  }
  path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def draw_map(layout: Layout, path: Path, map_cfg: Dict[str, Any]) -> None:
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.patches as mpatches
  import matplotlib.pyplot as plt

  fig, ax = plt.subplots(figsize=tuple(map_cfg["figsize"]))

  for box in layout.boxes:
    x0, x1, y0, y1 = box.bounds_xy()
    ax.add_patch(mpatches.Rectangle(
      (x0, y0), x1 - x0, y1 - y0,
      facecolor=PALETTE[box.kind][:3],
      edgecolor="black" if box.kind == "wall" else "none",
      linewidth=0.3, zorder=2 if box.kind == "wall" else 3,
    ))

  # Corridor band and doors, drawn so the walkable route is readable at a glance.
  wc = layout.corridor_width
  ax.add_patch(mpatches.Rectangle(
    (0.0, -0.5 * wc), layout.corridor_length, wc,
    facecolor=(0.93, 0.95, 0.98), edgecolor="none", zorder=1,
  ))
  ax.text(0.5 * layout.corridor_length, 0.0, "corridor",
          ha="center", va="center", fontsize=9, color="#4a6a90", zorder=4)

  for room in layout.rooms:
    cx, cy = room.center
    ax.text(cx, cy, room.name.replace("_", "\n"), ha="center", va="center",
            fontsize=9, zorder=5)
    dx, dy = room.door_center
    ax.plot([dx - 0.5 * room.door_width, dx + 0.5 * room.door_width], [dy, dy],
            color="#2a9d4a", linewidth=3.0, solid_capstyle="butt", zorder=6)
    ax.plot([dx], [dy], marker="o", markersize=3, color="#2a9d4a", zorder=6)

  handles = [
    mpatches.Patch(facecolor=PALETTE["wall"][:3], edgecolor="black", label="wall"),
    mpatches.Patch(facecolor=PALETTE["desk"][:3], label="desk"),
    mpatches.Patch(facecolor=PALETTE["cabinet"][:3], label="cabinet"),
    plt.Line2D([0], [0], color="#2a9d4a", linewidth=3, label="door (1.0 m)"),
  ]
  ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9)

  ax.set_aspect("equal")
  ax.set_xlabel("x [m]")
  ax.set_ylabel("y [m]")
  ax.set_title(
    f"{layout.layout_id} — corridor {layout.corridor_length:.1f} m x "
    f"{wc:.1f} m, {len(layout.rooms)} rooms, {len(layout.furniture())} objects"
  )
  ax.grid(True, linewidth=0.3, alpha=0.4)
  ax.margins(0.05)
  fig.tight_layout()
  fig.savefig(path, dpi=int(map_cfg["dpi"]))
  plt.close(fig)


def validate(layout: Layout, mjcf_path: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
  v = cfg["validate"]
  checks: Dict[str, Any] = {}

  if v.get("compile_mjcf", True):
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    checks["mjcf_compiles"] = True
    checks["ngeom"] = int(model.ngeom)
  else:
    checks["mjcf_compiles"] = None

  # Nothing may intrude into the corridor band, or the robot cannot walk it.
  band = 0.5 * float(v["min_corridor_clear_width"])
  intruders = [
    b.name for b in layout.boxes
    if _overlaps(b.bounds_xy(), (0.0, layout.corridor_length, -band, band))
  ]
  checks["corridor_clear"] = not intruders
  checks["corridor_intruders"] = intruders

  # Rooms must not overlap each other.
  overlapping = []
  for i, a in enumerate(layout.rooms):
    for b in layout.rooms[i + 1:]:
      if a.side != b.side:
        continue
      if _overlaps((*a.x_range, *a.y_range), (*b.x_range, *b.y_range)):
        overlapping.append((a.room_id, b.room_id))
  checks["rooms_disjoint"] = not overlapping
  checks["overlapping_rooms"] = overlapping

  # Each door must lie inside its own room's x-range.
  bad_doors = [
    r.room_id for r in layout.rooms
    if not (r.x_range[0] <= r.door_center[0] <= r.x_range[1])
  ]
  checks["doors_in_room_span"] = not bad_doors
  checks["bad_doors"] = bad_doors

  checks["every_room_has_furniture"] = all(
    any(b.room == r.name for b in layout.furniture()) for r in layout.rooms
  )
  return checks


def parse_args(argv=None) -> argparse.Namespace:
  root = repo_root()
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("--config", type=Path, default=root / "configs" / "layout_office.yaml")
  p.add_argument("--seed", type=int, default=None,
                 help="generate this one seed instead of the list in the config")
  p.add_argument("--out-dir", type=Path, default=None)
  p.add_argument("--results-root", type=Path, default=root / "results")
  p.add_argument("--repo-root", type=Path, default=root)
  return p.parse_args(argv)


def main(argv=None) -> int:
  args = parse_args(argv)
  cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
  root = Path(args.repo_root)
  seeds = [args.seed] if args.seed is not None else [int(s) for s in cfg["seeds"]]
  out_dir = Path(args.out_dir) if args.out_dir else root / cfg["out_dir"]
  out_dir.mkdir(parents=True, exist_ok=True)

  summaries = []
  all_ok = True
  for seed in seeds:
    layout = build_layout(seed, cfg)
    d = out_dir / layout.layout_id
    d.mkdir(parents=True, exist_ok=True)
    mjcf_path = d / "office.xml"
    write_mjcf(layout, mjcf_path)
    write_labels(layout, d / "labels.json")
    draw_map(layout, d / "map.png", cfg["map"])
    checks = validate(layout, mjcf_path, cfg)
    ok = all(v for k, v in checks.items() if isinstance(v, bool))
    all_ok = all_ok and ok

    summaries.append({
      "layout_id": layout.layout_id, "seed": seed, "dir": str(d),
      "corridor_length_m": layout.corridor_length,
      "corridor_width_m": layout.corridor_width,
      "num_rooms": len(layout.rooms),
      "num_objects": len(layout.furniture()),
      "num_walls": len(layout.walls()),
      "rooms": [r.name for r in layout.rooms],
      "checks": checks, "ok": ok,
    })
    print(f"{layout.layout_id:<16} corridor {layout.corridor_length:5.1f} m  "
          f"{len(layout.rooms)} rooms  {len(layout.furniture()):2d} objects  "
          f"{len(layout.walls()):2d} walls  "
          f"ngeom={checks.get('ngeom', '?')}  {'OK' if ok else 'FAIL'}")

  ctx = RunContext.open(
    results_root=args.results_root, subdir=cfg["results_subdir"],
    seed=seeds[0], config=cfg, config_path=args.config, root=root,
    extra={"seeds": seeds, "out_dir": str(out_dir)},
  )
  ctx.write_json("layouts.json", {"gate_passed": all_ok, "layouts": summaries})

  lines = ["# Step 1.2 — office layouts", "", ctx.revision_line(),
           f"run: `{ctx.run_dir.name}`  seeds: {seeds}",
           f"output: `{out_dir}`", "",
           "| layout | corridor | rooms | objects | walls | ngeom | checks |",
           "|---|---|---|---|---|---|---|"]
  for s in summaries:
    lines.append(
      "| {id} | {clen:.1f} x {cwid:.1f} m | {rooms} | {objs} | {walls} | "
      "{ngeom} | {verdict} |".format(
        id=s["layout_id"], clen=s["corridor_length_m"], cwid=s["corridor_width_m"],
        rooms=s["num_rooms"], objs=s["num_objects"], walls=s["num_walls"],
        ngeom=s["checks"].get("ngeom", "?"),
        verdict="PASS" if s["ok"] else "FAIL",
      )
    )
  ctx.write_text("report.md", "\n".join(lines) + "\n")

  print()
  print(f"GATE: {'PASSED' if all_ok else 'FAILED'}")
  print(f"results: {ctx.run_dir}")
  print(ctx.revision_line())
  return 0 if all_ok else 1


if __name__ == "__main__":
  raise SystemExit(main())
