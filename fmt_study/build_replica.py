#!/usr/bin/env python
"""Format study, Stage 4a: a MuJoCo replica of one MP3D house from its "drawing".

Allowed inputs (and only these): the navmesh's top-down occupancy, and the
bounding boxes + labels of furniture from the .house file. No mesh, no texture.

    walls      = non-navigable cells within `shell_m` of the navigable area, minus
                 the agent-radius margin the navmesh adds, minus furniture
                 footprints; merged into rectangles and extruded to wall height
    furniture  = one box per object of a furniture category, oriented by the
                 object's first axis, with its real height

Frames: MP3D .house is z-up, like MuJoCo, so the replica uses MP3D x, y directly
and z minus the floor height. Habitat (y-up) maps as mj = (x, -z, y - floor).

Writes <out>/office.xml + labels.json (the layout contract EpisodeRunner reads,
so the G1 stack runs in the replica unchanged), occupancy.png, and an IoU of the
replica's free space against the navmesh, which must reach `min_iou`.

    stage1/envs/streamvln-blackwell/bin/python fmt_study/build_replica.py \
        --config configs/fmt_study/replica.yaml --seed 0
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "fmt_study"))
from g1_vln.common.provenance import RunContext, repo_root  # noqa: E402
from make_routes import load_house  # noqa: E402


def rect_merge(mask):
    """Greedy rectangle cover of a boolean grid: row runs merged downward."""
    mask = mask.copy(); rects = []
    H, W = mask.shape
    for r in range(H):
        c = 0
        while c < W:
            if not mask[r, c]:
                c += 1; continue
            c1 = c
            while c1 < W and mask[r, c1]:
                c1 += 1
            r1 = r + 1
            while r1 < H and mask[r1, c:c1].all():
                r1 += 1
            mask[r:r1, c:c1] = False
            rects.append((r, r1, c, c1))
            c = c1
    return rects


def main(argv=None) -> int:
    import habitat_sim
    root = repo_root()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=root / "configs" / "fmt_study" / "replica.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results-root", type=Path, default=root / "results")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    scene = cfg["scene"]; res = float(cfg["resolution_m"])
    glb = root / cfg["scene_root"] / "mp3d" / scene / f"{scene}.glb"
    out = root / cfg["out_dir"]; out.mkdir(parents=True, exist_ok=True)
    regions, objects = load_house(glb.with_suffix(".house"))

    sim_cfg = habitat_sim.SimulatorConfiguration(); sim_cfg.scene_id = str(glb)
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [habitat_sim.agent.AgentConfiguration()]))
    pf = sim.pathfinder
    floor_y = float(cfg["floor_height_habitat"])
    nav = np.array(pf.get_topdown_view(res, floor_y), dtype=bool)   # [row = z, col = x]
    lo, _hi = pf.get_bounds(); x0, z0 = float(lo[0]), float(lo[2])
    sim.close()
    H, W = nav.shape

    def cell_center(r, c):  # habitat x, z of a cell centre
        return x0 + (c + 0.5) * res, z0 + (r + 0.5) * res

    # furniture footprints (habitat x-z grid), from oriented boxes
    furn_cats = set(cfg["furniture_categories"])
    zz, xx = np.meshgrid(z0 + (np.arange(H) + 0.5) * res, x0 + (np.arange(W) + 0.5) * res, indexing="ij")
    furn_mask = np.zeros_like(nav)
    furniture = []
    house_lines = [l.split() for l in glb.with_suffix(".house").read_text().splitlines()]
    cats = {int(f[1]): (f[5] if len(f) > 5 else "") for f in house_lines if f and f[0] == "C"}
    floor_mp = floor_y  # MP3D z == habitat y
    for f in house_lines:
        if not f or f[0] != "O":
            continue
        cat = cats.get(int(f[3]), "")
        if cat not in furn_cats:
            continue
        c = np.array([float(v) for v in f[4:7]]); a0 = np.array([float(v) for v in f[7:10]])
        rr = np.array([float(v) for v in f[13:16]])
        if rr.min() <= 0 or c[2] - rr[2] > floor_mp + float(cfg["max_object_base_m"]):
            continue  # degenerate, or hanging high (lamps, pictures)
        if c[2] + rr[2] - max(c[2] - rr[2], floor_mp) < 0.05:
            continue  # below the floor plane once clipped (e.g. a shower tray)
        yaw = math.atan2(a0[1], a0[0])
        hx, hy = rr[0], rr[1]
        bottom = max(c[2] - rr[2], floor_mp); top = c[2] + rr[2]
        # grid cell (habitat x, z) -> MP3D (x, y = -z); then into the box frame
        dxm, dym = xx - c[0], (-zz) - c[1]
        u = dxm * math.cos(yaw) + dym * math.sin(yaw)
        v = -dxm * math.sin(yaw) + dym * math.cos(yaw)
        inside = (np.abs(u) <= hx) & (np.abs(v) <= hy)
        on_floor = bool(bottom - floor_mp <= float(cfg["floor_standing_base_m"]))
        furniture.append({"name": f"obj_{f[1]}_{cat}", "category": cat, "center": [c[0], c[1], (bottom + top) / 2 - floor_mp],
                          "half": [hx, hy, (top - bottom) / 2], "yaw": yaw, "on_floor": on_floor,
                          "bottom": bottom - floor_mp, "top": top - floor_mp, "mask": inside})

    agent_r = float(cfg["agent_radius_m"])
    dist_to_nav = ndimage.distance_transform_edt(~nav) * res
    blocked = dist_to_nav > agent_r          # where the geometry actually is
    for o in furniture:
        if o["on_floor"]:
            # A bounding box overstates concave furniture (an L-shaped sofa's box
            # covers the open floor inside the L). The "drawing" also has the
            # occupancy, so the footprint is the box clipped to blocked cells.
            o["mask"] = o["mask"] & blocked
            furn_mask |= o["mask"]
    shell = (~nav) & (dist_to_nav > agent_r) & (dist_to_nav <= float(cfg["shell_m"]))
    furn_grown = ndimage.binary_dilation(furn_mask, iterations=max(1, int(round(agent_r / res))))
    # Furniture standing against a wall must not delete that wall: the outer
    # ring of the shell is always wall (the first replica lost the wall behind
    # a TV unit and the camera saw out of the house).
    outer = (~nav) & (dist_to_nav > float(cfg["shell_m"]) - float(cfg["outer_ring_m"])) & (dist_to_nav <= float(cfg["shell_m"]))
    walls = (shell & ~furn_grown) | outer
    rects = rect_merge(walls)

    wh = float(cfg["wall_height_m"])
    geoms, boxes = [], []
    for i, (r0, r1, c0, c1) in enumerate(rects):
        xa, za = cell_center(r0, c0); xb, zb = cell_center(r1 - 1, c1 - 1)
        cx, cz = (xa + xb) / 2, (za + zb) / 2
        hx, hz = (c1 - c0) * res / 2, (r1 - r0) * res / 2
        mx, my = cx, -cz
        geoms.append(f'<geom name="wall_{i}" type="box" size="{hx:.4f} {hz:.4f} {wh/2:.4f}" pos="{mx:.4f} {my:.4f} {wh/2:.4f}" material="wall_mat"/>')
        boxes.append({"name": f"wall_{i}", "kind": "wall", "center": [mx, my, wh / 2], "half": [hx, hz, wh / 2]})
    colors = cfg["category_colors"]
    mats = "\n".join(f'    <material name="{k}_mat" rgba="{v}" specular="0.1" shininess="0.1"/>' for k, v in colors.items())
    for o in furniture:
        mat = o["category"] if o["category"] in colors else "default"
        if o["on_floor"]:
            zc, hz = (o["bottom"] + o["top"]) / 2, (o["top"] - o["bottom"]) / 2
            for j, (r0, r1, c0, c1) in enumerate(rect_merge(o["mask"])):
                xa, za = cell_center(r0, c0); xb, zb = cell_center(r1 - 1, c1 - 1)
                mx, my = (xa + xb) / 2, -(za + zb) / 2
                hx, hy = (c1 - c0) * res / 2, (r1 - r0) * res / 2
                geoms.append(f'<geom name="{o["name"]}_{j}" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
                             f'pos="{mx:.4f} {my:.4f} {zc:.4f}" material="{mat}_mat"/>')
                boxes.append({"name": f'{o["name"]}_{j}', "kind": "furniture", "category": o["category"],
                              "center": [mx, my, zc], "half": [hx, hy, hz]})
            continue
        q = (math.cos(o["yaw"] / 2), 0.0, 0.0, math.sin(o["yaw"] / 2))
        cx, cy, cz = o["center"]; hx, hy, hz = o["half"]
        geoms.append(f'<geom name="{o["name"]}" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" pos="{cx:.4f} {cy:.4f} {cz:.4f}" '
                     f'quat="{q[0]:.5f} {q[1]:.5f} {q[2]:.5f} {q[3]:.5f}" material="{mat}_mat"/>')
        ext = abs(hx * math.cos(o["yaw"])) + abs(hy * math.sin(o["yaw"])), abs(hx * math.sin(o["yaw"])) + abs(hy * math.cos(o["yaw"]))
        boxes.append({"name": o["name"], "kind": "furniture", "category": o["category"],
                      "center": [cx, cy, cz], "half": [ext[0], ext[1], hz]})

    # lights on a grid over the navigable area
    lights, k = [], 0
    step = int(round(float(cfg["light_spacing_m"]) / res))
    for r in range(step // 2, H, step):
        for c in range(step // 2, W, step):
            if nav[max(0, r - 2):r + 3, max(0, c - 2):c + 3].any():
                x, z = cell_center(r, c)
                lights.append(f'<light name="l{k}" pos="{x:.3f} {-z:.3f} {wh - 0.1:.3f}" dir="0 0 -1" directional="false" '
                              f'diffuse="0.45 0.45 0.43" specular="0.05 0.05 0.05" attenuation="1 0 0.05" castshadow="false"/>'); k += 1
    xml = f"""<mujoco model="{scene}_replica">
  <compiler angle="radian" autolimits="true"/>
  <asset>
{mats}
  </asset>
  <worldbody>
    <light name="fill_0" directional="true" dir="0.3 0.4 -0.87" pos="0 0 5" diffuse="0.35 0.35 0.34" specular="0 0 0" castshadow="false"/>
    <light name="fill_1" directional="true" dir="-0.3 -0.4 -0.87" pos="0 0 5" diffuse="0.35 0.35 0.34" specular="0 0 0" castshadow="false"/>
    {chr(10).join('    ' + l for l in lights)}
    <body name="office" pos="0 0 0">
      <geom name="ceiling" type="box" size="{(W * res) / 2 + 1:.3f} {(H * res) / 2 + 1:.3f} 0.03" pos="{x0 + W * res / 2:.3f} {-(z0 + H * res / 2):.3f} {wh + 0.03:.3f}" material="ceiling_mat" contype="0" conaffinity="0"/>
{chr(10).join('      ' + g for g in geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    (out / "office.xml").write_text(xml)

    # IoU of free space: replica obstacles (walls + furniture) grown by the agent
    # radius, vs. the navmesh's navigable cells, inside the house shell.
    occ = walls | furn_mask
    replica_free = ~ndimage.binary_dilation(occ, iterations=max(1, int(round(agent_r / res))))
    region = dist_to_nav <= float(cfg["shell_m"])
    rf, nf = replica_free & region, nav & region
    iou = float((rf & nf).sum() / max((rf | nf).sum(), 1))
    false_free = float((rf & ~nf).sum() * res * res)      # replica open, navmesh blocked
    false_block = float((nf & ~rf).sum() * res * res)     # navmesh open, replica blocked

    rooms = [{"name": r["name"] or "room", "id": f"region_{r['index']}",
              "x_range": [float(r["min"][0]), float(r["max"][0])],
              "y_range": [float(-r["max"][2]), float(-r["min"][2])],
              "center": [float((r["min"][0] + r["max"][0]) / 2), float(-(r["min"][2] + r["max"][2]) / 2)]}
             for r in regions]
    labels = {"layout_id": f"{scene}_replica", "scene": scene, "units": "m", "frame": "mujoco = mp3d x, y; z - floor",
              "floor_height_habitat": floor_y, "wall_height": wh, "rooms": rooms,
              "objects": [{"name": o["name"], "type": o["category"], "pos": o["center"], "half_extents": o["half"], "on_floor": o["on_floor"]} for o in furniture],
              "boxes": boxes, "corridor": {"x_range": [0, 0], "y_range": [0, 0]}}
    (out / "labels.json").write_text(json.dumps(labels, indent=1))
    try:
        from PIL import Image
        img = np.zeros((H, W, 3), np.uint8); img[nav] = (230, 230, 230); img[walls] = (60, 60, 60); img[furn_mask] = (200, 120, 60)
        Image.fromarray(img[::-1]).save(out / "occupancy.png")
    except Exception:  # noqa: BLE001
        pass
    rep = {"iou_free_space": round(iou, 4), "false_free_m2": round(false_free, 2),
           "false_block_m2": round(false_block, 2), "nav_free_m2": round(float(nf.sum()) * res * res, 2), "min_iou": cfg["min_iou"], "walls": len(rects),
           "furniture": len(furniture), "lights": k, "grid": [H, W], "resolution_m": res}
    ctx = RunContext.open(results_root=a.results_root, subdir=cfg["results_subdir"], seed=a.seed,
                          config=cfg, config_path=a.config, root=root, extra=rep)
    ctx.write_json("replica_report.json", rep)
    print(json.dumps(rep, indent=1)); print(ctx.revision_line())
    return 0 if iou >= float(cfg["min_iou"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
