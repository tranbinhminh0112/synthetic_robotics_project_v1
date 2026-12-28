"""Overlay images for single-decision results (forward view | pixel-goal view | top-down)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PANEL_H = 480
TRAJ_COLOR = (0, 255, 255)
GOAL_COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)
LINE_H = 18
ASCII_ARROWS = str.maketrans({"↑": "^", "←": "<", "→": ">", "↓": "v"})  # PIL's default font has no arrows


def _goal_view_panel(record, viewpoint):
    rgb, _ = viewpoint.frame(record["goal_view"])
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    uv, visible = viewpoint.camera(record["goal_view"]).ground_to_pixel(np.asarray(record["trajectory_xy"]))
    points = [tuple(p) for p, ok in zip(uv, visible) if ok]
    if len(points) > 1:
        draw.line(points, fill=TRAJ_COLOR, width=4)
    u, v = record["pixel_goal_uv"]
    draw.ellipse([u - 9, v - 9, u + 9, v + 9], outline=GOAL_COLOR, width=4)
    draw.text((8, 8), f"{record['goal_view']} view · green: S2 pixel goal · cyan: S1 plan", fill=(255, 255, 0))
    return img


def _top_down_panel(record, size=PANEL_H, meters_ahead=6.0):
    scale = (size - 20) / meters_ahead
    img = Image.new("RGB", (size, size), (25, 25, 25))
    draw = ImageDraw.Draw(img)

    def px(xy):  # body (x fwd, y left) -> panel pixels, robot at bottom centre
        return (size / 2 - xy[1] * scale, size - 20 - xy[0] * scale)

    half_width = size / 2 / scale
    for r in range(1, int(meters_ahead)):
        draw.line([px((r, -half_width)), px((r, half_width))], fill=(60, 60, 60))
    draw.line([px(p) for p in record["trajectory_xy"]], fill=TRAJ_COLOR, width=3)
    if "goal_body_xy" in record:
        x, y = px(record["goal_body_xy"])
        draw.ellipse([x - 7, y - 7, x + 7, y + 7], outline=GOAL_COLOR, width=3)
    draw.polygon([px((0.25, 0)), px((-0.1, 0.12)), px((-0.1, -0.12))], fill=TEXT_COLOR)
    draw.text((8, 8), "top-down · 1 m grid · forward = up", fill=(200, 200, 200))
    return img


def draw_overlay(record: dict, viewpoint, path: Path) -> None:
    forward_rgb, _ = viewpoint.frame("forward")
    panels = [Image.fromarray(forward_rgb)]
    lines = [f"{record['case_id']}: {record['instruction']}"]
    lines += [f"S2[{c['view']}] -> {c['text']!r} ({c['latency_s']:.2f}s)" for c in record["s2_calls"]]
    if record["outcome"] == "pixel_goal":
        panels += [_goal_view_panel(record, viewpoint), _top_down_panel(record)]
        lines.append(f"pixel goal {tuple(record['pixel_goal_uv'])} · plan end {record['trajectory_end_xy']} m · "
                     f"len {record['trajectory_len_m']:.2f} m · S1 {record['s1_latency_s']:.2f}s")
    else:
        lines.append(f"{record['outcome']}: {record['actions']}")

    panels = [p.resize((p.width * PANEL_H // p.height, PANEL_H)) for p in panels]
    canvas = Image.new("RGB", (sum(p.width for p in panels), PANEL_H + LINE_H * len(lines) + 10))
    x = 0
    for p in panels:
        canvas.paste(p, (x, 0))
        x += p.width
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        draw.text((8, PANEL_H + 6 + LINE_H * i), line.translate(ASCII_ARROWS)[:220], fill=TEXT_COLOR)
    canvas.save(path)
