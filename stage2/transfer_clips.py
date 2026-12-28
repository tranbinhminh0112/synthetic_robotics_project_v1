#!/usr/bin/env python
"""Stage 2 step 2: photorealistic re-rendering of the raw clips with Cosmos3-Nano.

Reads the clip directories written by stage2/record_clips.py and sends one
Cosmos3 *video transfer* request per (clip, lighting/material variant) to a
running vLLM-Omni server, conditioned on the precomputed depth / segmentation /
edge control videos. The model is never loaded in this process: the server
holds it, this script only builds requests and stores what comes back.

The request is built exactly like the upstream cookbook
(third_party/stage2/cosmos3/cookbooks/cosmos3/generator/transfer/
run_video_transfer_with_vllm_omni.ipynb, `build_transfer_request`): multipart
form fields for the generic video API, plus an `extra_params` JSON with one
block per control hint (`{"control_path": ...}`) and the transfer options. The
only additions are the per-hint `control_weight` (accepted by the pinned
vLLM-Omni, vllm_omni/diffusion/models/cosmos3/transfer.py:31,254) and an
explicit `emphasize_control_in_prompt`, both from the YAML.

Start the server first (see the report / NOTES for the exact command), then:

    envs/cosmos3/bin/python stage2/transfer_clips.py --config configs/stage2_transfer.yaml --seed 0
    envs/cosmos3/bin/python stage2/transfer_clips.py --config configs/stage2_transfer.yaml --seed 0 --dry-run
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import string
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

from g1_vln.common.provenance import RunContext, repo_root  # noqa: E402

# Hint names understood by the server, in the order it packs them
# (vllm_omni/diffusion/models/cosmos3/transfer.py:30, ordered_hints at :124-125).
TRANSFER_HINT_KEYS = ("edge", "blur", "depth", "seg", "wsm")
# Fields a hint block may carry (transfer.py:31-38); anything else is rejected
# server-side (transfer.py:247-252), so it is rejected here first.
HINT_FIELDS = {
    "edge": {"control_path", "control", "control_weight", "preset_edge_threshold"},
    "blur": {"control_path", "control", "control_weight", "preset_blur_strength"},
    "depth": {"control_path", "control", "control_weight"},
    "seg": {"control_path", "control", "control_weight"},
    "wsm": {"control_path", "control", "control_weight"},
}
# The pipeline rounds the chunk length up to 4k+1 (pipeline_cosmos3.py:3480-3482).
VAE_TEMPORAL_COMPRESSION = 4


# --------------------------------------------------------------------------- #
# Upstream facts read from the installed vLLM-Omni source (not re-typed here)
# --------------------------------------------------------------------------- #
def upstream_bucket_table() -> Tuple[Dict[str, Dict[str, Tuple[int, int]]], str]:
    """VIDEO_RES_SIZE_INFO from vllm_omni/diffusion/models/cosmos3/utils.py.

    Read with `ast` instead of importing: importing the cosmos3 package pulls in
    the whole pipeline (torch, diffusers, vllm), which the client does not need.
    """
    spec = importlib.util.find_spec("vllm_omni")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("vllm_omni is not installed in this interpreter; use envs/cosmos3/bin/python")
    path = Path(list(spec.submodule_search_locations)[0]) / "diffusion/models/cosmos3/utils.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        target = getattr(node, "target", None) or (node.targets[0] if isinstance(node, ast.Assign) else None)
        if isinstance(target, ast.Name) and target.id == "VIDEO_RES_SIZE_INFO":
            table = ast.literal_eval(node.value)
            return {k: {r: tuple(s) for r, s in v.items()} for k, v in table.items()}, str(path)
    raise RuntimeError(f"VIDEO_RES_SIZE_INFO not found in {path}")


def transfer_bucket(table, resolution: str, h: int, w: int) -> Tuple[int, int, str]:
    """Same rule as find_closest_target_size (cosmos3/action.py:186-201) and
    _transfer_bucket_size (pipeline_cosmos3.py:3134-3145): nearest h/w ratio."""
    if str(resolution) not in table:
        raise ValueError(f"resolution {resolution!r} not in upstream buckets {sorted(table)}")
    best, best_diff = None, float("inf")
    for ratio, (cw, ch) in table[str(resolution)].items():
        diff = abs(h / w - ch / cw)
        if diff < best_diff:
            best, best_diff = (cw, ch, ratio), diff
    cw, ch, ratio = best
    return ch, cw, ratio


def pixel_mapping(src_h: int, src_w: int, dst_h: int, dst_w: int) -> Dict[str, Any]:
    """How a source pixel lands in the output: resize_center_crop_uint8_cthw
    (transfer.py:520-532) scales by max(dst/src) with ceil, then centre-crops.
    Needed later to compare generated frames with the recorded geometry."""
    scale = max(dst_w / src_w, dst_h / src_h)
    rh, rw = int(np.ceil(scale * src_h)), int(np.ceil(scale * src_w))
    top, left = (rh - dst_h) // 2, (rw - dst_w) // 2
    return {"scale": scale, "resized_hw": [rh, rw], "crop_top": top, "crop_left": left,
            "output_hw": [dst_h, dst_w],
            "note": "out_px = src_px * scale - [crop_left, crop_top]; source rows/cols "
                    "outside the crop are lost (upstream resize_center_crop_uint8_cthw)"}


# --------------------------------------------------------------------------- #
# Clip discovery and validation
# --------------------------------------------------------------------------- #
def probe_video(path: Path) -> Dict[str, Any]:
    """Frame count, fps and size by decoding the file (no trust in headers)."""
    import imageio.v3 as iio

    meta = iio.immeta(path, plugin="pyav")
    n, hw = 0, None
    for frame in iio.imiter(path, plugin="pyav"):
        if hw is None:
            hw = frame.shape[:2]
        n += 1
    return {"frames": n, "fps": float(meta.get("fps") or 0.0),
            "height": int(hw[0]) if hw else 0, "width": int(hw[1]) if hw else 0}


def discover_clips(clips_dir: Path) -> List[Path]:
    return sorted(p.parent for p in clips_dir.glob("*/meta.json"))


def validate_clip(clip_dir: Path, controls: Dict[str, Dict[str, Any]], smp: Dict[str, Any]) -> Dict[str, Any]:
    meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
    problems: List[str] = []
    probes: Dict[str, Any] = {}
    for hint, c in controls.items():
        f = clip_dir / c["file"]
        if not f.is_file():
            problems.append(f"missing {c['file']}")
            continue
        probes[hint] = probe_video(f)
    if probes:
        frames = {k: v["frames"] for k, v in probes.items()}
        sizes = {k: (v["height"], v["width"]) for k, v in probes.items()}
        fpss = {k: round(v["fps"], 3) for k, v in probes.items()}
        if len(set(frames.values())) != 1:
            problems.append(f"control frame counts differ: {frames}")
        if len(set(sizes.values())) != 1:
            problems.append(f"control sizes differ: {sizes}")
        if len(set(fpss.values())) != 1:
            problems.append(f"control fps differ: {fpss}")
        n = next(iter(frames.values()))
        if n != int(meta["frames"]):
            problems.append(f"video has {n} frames but meta.json says {meta['frames']}")
        if not (int(smp["min_frames"]) <= n <= int(smp["max_frames"])):
            problems.append(f"{n} frames outside [{smp['min_frames']}, {smp['max_frames']}]")
        if abs(next(iter(fpss.values())) - float(meta["fps"])) > 1e-3:
            problems.append(f"fps {fpss} != meta fps {meta['fps']}")
    first = next(iter(probes.values()), {"frames": 0, "height": 0, "width": 0, "fps": 0.0})
    return {"clip_dir": clip_dir, "clip_id": meta.get("clip_id", clip_dir.name), "meta": meta,
            "frames": first["frames"], "height": first["height"], "width": first["width"],
            "fps": float(meta["fps"]), "probes": probes, "problems": problems}


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #
class _Strict(dict):
    def __missing__(self, key):
        raise KeyError(f"prompt template uses unknown placeholder {{{key}}}")


def fill_template(node: Any, values: Dict[str, Any]) -> Any:
    """Format every string; a string that is exactly '{key}' keeps the value's type."""
    if isinstance(node, dict):
        return {k: fill_template(v, values) for k, v in node.items()}
    if isinstance(node, list):
        return [fill_template(v, values) for v in node]
    if isinstance(node, str):
        parsed = list(string.Formatter().parse(node))
        if len(parsed) == 1 and parsed[0][0] == "" and parsed[0][1] and not parsed[0][2]:
            key = parsed[0][1]
            if key not in values:
                raise KeyError(f"prompt template uses unknown placeholder {{{key}}}")
            return values[key]
        return node.format_map(_Strict(values))
    return node


def compact_json(obj: Any) -> str:
    # Same serialisation as the notebook's compact_json_file (json line 171).
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":"))


# --------------------------------------------------------------------------- #
# Request
# --------------------------------------------------------------------------- #
def build_request(clip: Dict[str, Any], variant: Dict[str, Any], seed: int, cfg: Dict[str, Any],
                  controls: Dict[str, Dict[str, Any]], negative: str, bucket: Tuple[int, int, str]
                  ) -> Dict[str, str]:
    smp = cfg["sampling"]
    out_h, out_w, ratio = bucket
    n = int(clip["frames"])
    values = dict(variant)
    values.update({
        "instruction": clip["meta"].get("instruction", ""),
        "duration_s": round(n / clip["fps"], 3), "frames": n, "fps": int(round(clip["fps"])),
        "width": out_w, "height": out_h, "aspect_ratio": ratio,
    })
    prompt = fill_template(cfg["prompt"]["template"], values)

    extra: Dict[str, Any] = {
        "use_resolution_template": bool(smp["use_resolution_template"]),
        "use_duration_template": bool(smp["use_duration_template"]),
        "guardrails": bool(cfg["server"]["guardrails"]),
    }
    for hint in TRANSFER_HINT_KEYS:          # server order, see ordered_hints
        if hint not in controls:
            continue
        c = controls[hint]
        block = {"control_path": str((clip["clip_dir"] / c["file"]).resolve())}
        if c.get("control_weight") is not None:
            block["control_weight"] = float(c["control_weight"])
        if hint == "edge" and c.get("preset_edge_threshold"):
            block["preset_edge_threshold"] = str(c["preset_edge_threshold"])
        unknown = set(block) - HINT_FIELDS[hint]
        if unknown:
            raise ValueError(f"hint {hint}: fields {unknown} are not accepted upstream")
        extra[hint] = block
    extra.update({
        "resolution": str(smp["resolution"]),
        "control_guidance": float(smp["control_guidance"]),
        "num_video_frames_per_chunk": int(smp["num_video_frames_per_chunk"]),
        "num_conditional_frames": int(smp["num_conditional_frames"]),
        "num_first_chunk_conditional_frames": int(smp["num_first_chunk_conditional_frames"]),
        "share_vision_temporal_positions": bool(smp["share_vision_temporal_positions"]),
        "emphasize_control_in_prompt": bool(smp["emphasize_control_in_prompt"]),
        "max_frames": n,
    })
    return {
        "prompt": compact_json(prompt),
        "negative_prompt": negative,
        # README (transfer/README.md:318-321): `size` should match the bucket.
        "size": f"{out_w}x{out_h}",
        "num_frames": str(n),
        "fps": str(int(round(clip["fps"]))),
        "num_inference_steps": str(int(smp["num_inference_steps"])),
        "guidance_scale": str(float(smp["guidance_scale"])),
        "flow_shift": str(float(smp["flow_shift"])),
        "seed": str(int(seed)),
        "extra_params": json.dumps(extra, separators=(",", ":")),
    }


def check_server(base_url: str) -> Dict[str, Any]:
    import requests

    r = requests.get(f"{base_url.rstrip('/')}/v1/models", timeout=30)
    r.raise_for_status()
    return r.json()


def send(base_url: str, form: Dict[str, str], timeout_s: float) -> Tuple[bytes, Dict[str, str], float]:
    import requests

    t0 = time.time()
    r = requests.post(f"{base_url.rstrip('/')}/v1/videos/sync", data=form,
                      headers={"Accept": "video/mp4"}, timeout=timeout_s)
    wall = time.time() - t0
    if not r.ok:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:2000]}")
    if r.content[4:8] != b"ftyp":
        raise RuntimeError("response is not an MP4 (no ftyp box)")
    return r.content, dict(r.headers), wall


# --------------------------------------------------------------------------- #
def parse_args(argv=None) -> argparse.Namespace:
    root = repo_root()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=root / "configs" / "stage2_transfer.yaml")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--clips-dir", type=Path, default=None, help="override clips_dir")
    p.add_argument("--out-dir", type=Path, default=None, help="override out_dir")
    p.add_argument("--server-url", default=None, help="override server.base_url")
    p.add_argument("--limit", type=int, default=None, help="first N clips only")
    p.add_argument("--overwrite", action="store_true", help="redo outputs that already exist")
    p.add_argument("--dry-run", action="store_true",
                   help="validate inputs and print the exact requests; no server, no model")
    p.add_argument("--results-root", type=Path, default=root / "results")
    p.add_argument("--repo-root", type=Path, default=root)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else int(cfg["seed"])
    root = Path(args.repo_root)
    clips_dir = Path(args.clips_dir) if args.clips_dir else root / cfg["clips_dir"]
    out_root = Path(args.out_dir) if args.out_dir else root / cfg["out_dir"]
    base_url = args.server_url or cfg["server"]["base_url"]
    smp = cfg["sampling"]

    controls = {k: v for k, v in cfg["controls"].items() if v.get("enabled", True)}
    bad = set(controls) - set(TRANSFER_HINT_KEYS)
    if bad or not controls:
        raise SystemExit(f"controls must be a non-empty subset of {TRANSFER_HINT_KEYS}; bad: {bad}")
    weights = [float(c.get("control_weight", 1.0)) for c in controls.values()]
    if any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
        raise SystemExit(f"control weights must be finite, >= 0, positive sum (transfer.py:128-135): {weights}")

    table, table_src = upstream_bucket_table()
    negative = compact_json(json.loads((root / cfg["prompt"]["negative_prompt_file"]).read_text()))
    variants = cfg["prompt"]["variants"]
    k = int(cfg["prompt"]["variants_per_clip"])
    if not 1 <= k <= len(variants):
        raise SystemExit(f"variants_per_clip={k} must be in [1, {len(variants)}]")

    clip_dirs = discover_clips(clips_dir)
    if args.limit:
        clip_dirs = clip_dirs[: args.limit]
    if not clip_dirs:
        raise SystemExit(f"no clips (*/meta.json) under {clips_dir}")

    ctx = RunContext.open(results_root=args.results_root, subdir=cfg["results_subdir"], seed=seed,
                          config=cfg, config_path=args.config, root=root,
                          extra={"clips_dir": str(clips_dir), "out_dir": str(out_root),
                                 "server": base_url, "dry_run": bool(args.dry_run),
                                 "bucket_table_source": table_src})
    print(ctx.revision_line())
    print(f"clips_dir: {clips_dir}   out_dir: {out_root}   dry_run: {args.dry_run}")

    # ---- validate every clip before sending anything ---------------------- #
    clips = [validate_clip(d, controls, smp) for d in clip_dirs]
    print("\n| clip | frames | fps | src WxH | problems |")
    print("|---|---|---|---|---|")
    for c in clips:
        print(f"| {c['clip_id']} | {c['frames']} | {c['fps']:g} | {c['width']}x{c['height']} | "
              f"{'; '.join(c['problems']) or 'ok'} |")
    invalid = [c for c in clips if c["problems"]]

    # ---- one request per (clip, variant); seeds drawn from the run seed --- #
    rng = np.random.default_rng(seed)
    jobs: List[Dict[str, Any]] = []
    for c in clips:
        picks = rng.choice(len(variants), size=k, replace=False)
        req_seeds = rng.integers(0, 2**31 - 1, size=k)
        if c["problems"]:
            continue
        bucket = transfer_bucket(table, str(smp["resolution"]), c["height"], c["width"])
        for vi, rs in zip(picks, req_seeds):
            v = variants[int(vi)]
            form = build_request(c, v, int(rs), cfg, controls, negative, bucket)
            jobs.append({"clip": c, "variant": v["name"], "seed": int(rs), "bucket": bucket, "form": form})

    total_w = sum(float(controls[h].get("control_weight", 1.0)) for h in controls)
    print(f"\nrequests: {len(jobs)} ({len(clips) - len(invalid)} valid clips x {k} variants); "
          f"invalid clips: {len(invalid)}")
    if jobs:
        h, w, ratio = jobs[0]["bucket"]
        print(f"output bucket: {w}x{h} (resolution {smp['resolution']}, aspect {ratio}) from "
              f"{jobs[0]['clip']['width']}x{jobs[0]['clip']['height']} source")
        print("normalised control weights (server-side): " + ", ".join(
            f"{hint}={float(controls[hint].get('control_weight', 1.0)) / total_w:.3f}"
            for hint in TRANSFER_HINT_KEYS if hint in controls))

    request_log = []
    for j in jobs:
        request_log.append({"clip_id": j["clip"]["clip_id"], "variant": j["variant"], "seed": j["seed"],
                            "url": f"{base_url.rstrip('/')}/v1/videos/sync", "form": j["form"]})
    ctx.write_text("requests.jsonl", "".join(json.dumps(r) + "\n" for r in request_log))

    if args.dry_run:
        if jobs:
            first = dict(jobs[0]["form"])
            print("\n=== exact request #1: POST", request_log[0]["url"], "(multipart form, Accept: video/mp4) ===")
            print(json.dumps({**first, "prompt": json.loads(first["prompt"]),
                              "negative_prompt": f"<{len(first['negative_prompt'])} chars from "
                                                 f"{cfg['prompt']['negative_prompt_file']}>",
                              "extra_params": json.loads(first["extra_params"])}, indent=2))
            print("\n(form values are sent as strings; `prompt` and `extra_params` are the compact JSON "
                  "strings shown expanded above)")
            print("\nall requests:")
            for r in request_log:
                print(f"  {r['clip_id']:<28} {r['variant']:<24} seed={r['seed']}")
        checks = {"clips_found": bool(clips), "all_clips_valid": not invalid, "requests_built": bool(jobs)}
        passed = all(checks.values())
        ctx.write_json("summary.json", {"dry_run": True, "gate_passed": passed, "checks": checks,
                                        "clips": [{k2: v2 for k2, v2 in c.items() if k2 != "clip_dir"}
                                                  for c in clips]})
        print()
        for name, ok in checks.items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        print(f"\nDRY RUN: {'PASSED' if passed else 'FAILED'}   requests logged: {ctx.path('requests.jsonl')}")
        return 0 if passed else 1

    # ---- real run --------------------------------------------------------- #
    models = check_server(base_url)
    print(f"server models: {[m.get('id') for m in models.get('data', [])]}")
    results = []
    for j in jobs:
        c = j["clip"]
        out_dir = out_root / c["clip_id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        mp4, js = out_dir / f"{j['variant']}.mp4", out_dir / f"{j['variant']}.json"
        if mp4.is_file() and js.is_file() and not args.overwrite:
            print(f"  skip {c['clip_id']}/{j['variant']} (exists)")
            results.append(json.loads(js.read_text()))
            continue
        print(f"  {c['clip_id']}/{j['variant']} seed={j['seed']} ...", flush=True)
        try:
            data, headers, wall = send(base_url, j["form"], float(cfg["server"]["timeout_s"]))
        except Exception as exc:  # noqa: BLE001 -- record and continue with the next clip
            (out_dir / f"{j['variant']}.error.txt").write_text(str(exc))
            print(f"    FAILED: {str(exc)[:300]}")
            results.append({"clip_id": c["clip_id"], "variant": j["variant"], "error": str(exc)[:2000]})
            continue
        tmp = mp4.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(mp4)
        probe = probe_video(mp4)
        h, w, ratio = j["bucket"]
        rec = {
            "clip_id": c["clip_id"], "variant": j["variant"], "seed": j["seed"],
            "source_clip": str(c["clip_dir"]), "output": str(mp4),
            "prompt": json.loads(j["form"]["prompt"]),
            "control_weights": {hh: controls[hh].get("control_weight") for hh in controls},
            "extra_params": json.loads(j["form"]["extra_params"]),
            "form_scalars": {kk: vv for kk, vv in j["form"].items()
                             if kk not in ("prompt", "negative_prompt", "extra_params")},
            "timing": {"wall_s": round(wall, 2),
                       "server_inference_s": headers.get("X-Inference-Time-S") or headers.get("x-inference-time-s")},
            "output_probe": probe,
            "expected": {"frames": c["frames"], "height": h, "width": w},
            "pixel_mapping": pixel_mapping(c["height"], c["width"], h, w),
            "run_id": ctx.run_dir.name, "git": ctx.git,
        }
        js.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"    {probe['frames']} frames {probe['width']}x{probe['height']} in {wall:.0f}s")
        results.append(rec)

    ok = [r for r in results if "error" not in r]
    checks = {
        "all_requests_succeeded": len(ok) == len(jobs) and bool(jobs),
        "frame_counts_match": all(r["output_probe"]["frames"] == r["expected"]["frames"] for r in ok),
        "sizes_match_bucket": all((r["output_probe"]["height"], r["output_probe"]["width"]) ==
                                  (r["expected"]["height"], r["expected"]["width"]) for r in ok),
        "no_invalid_clips": not invalid,
    }
    passed = all(checks.values())
    ctx.write_json("summary.json", {"dry_run": False, "gate_passed": passed, "checks": checks,
                                    "results": results})
    lines = ["# Stage 2 step 2 — Cosmos3 transfer", "", ctx.revision_line(),
             f"run: `{ctx.run_dir.name}`  seed: {seed}", f"output: `{out_root}`", "",
             "| clip | variant | seed | frames | WxH | wall s |", "|---|---|---|---|---|---|"]
    for r in ok:
        p = r["output_probe"]
        lines.append(f"| {r['clip_id']} | {r['variant']} | {r['seed']} | {p['frames']} | "
                     f"{p['width']}x{p['height']} | {r['timing']['wall_s']} |")
    lines += ["", "| check | result |", "|---|---|"]
    lines += [f"| {kk} | {'PASS' if vv else 'FAIL'} |" for kk, vv in checks.items()]
    ctx.write_text("report.md", "\n".join(lines) + "\n")
    print()
    for kk, vv in checks.items():
        print(f"  [{'PASS' if vv else 'FAIL'}] {kk}")
    print(f"\nGATE: {'PASSED' if passed else 'FAILED'}\nresults: {ctx.run_dir}\n{ctx.revision_line()}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
