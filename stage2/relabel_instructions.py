#!/usr/bin/env python
"""Stage 2 step 5: relabel recorded clips with VLM-written instructions.

For each clip written by stage2/record_clips.py, a handful of keyframes from
its egocentric RGB video plus the scene's ground-truth room/object list go to a
LOCAL VLM (Qwen3.8 served by vLLM, OpenAI-compatible API), which writes one
R2R-style instruction. A deterministic filter then rejects any instruction that

* names an entity that does not exist in the scene (``hallucinated_entity``),
* uses a word outside the closed scene vocabulary (``out_of_vocabulary``,
  only with ``filter.strict_closed_vocab``),
* says an object is in a room that does not hold that object type
  (``object_room_mismatch``),
* does not name the goal room / object (``goal_not_mentioned``),
* is empty or outside the word budget (``empty`` / ``length``).

Matching rule (the whole of it; see ``SceneVocab`` and ``check_instruction``):
lowercase, drop possessive 's, turn ``_ - /`` into spaces, split into
``[a-z]+`` / number tokens, then scan left to right taking the LONGEST phrase
(scene room / object / alias / generic / forbidden, each also in its plural
form) that starts at the current token. Scene phrases win over forbidden ones.
A token that matches no phrase is accepted only if it is a number or in
``filter.function_words``; otherwise it is out of vocabulary.

    /home/ubuntu/github/vlm_inference_qwen3.8/.venv/bin/python \\
        stage2/relabel_instructions.py --config configs/stage2_relabel.yaml --seed 0
    ... --dry-run                         # print prompts + inputs, no model call
    ... --dry-run --mock-responses F.yaml # run the filter on given texts
    ... --self-test                       # filter-only canned cases
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from g1_vln.common.provenance import RunContext, repo_root  # noqa: E402

REASON_ORDER = ["empty", "length", "hallucinated_entity", "object_room_mismatch",
                "out_of_vocabulary", "goal_not_mentioned"]


# --------------------------------------------------------------------------
# Text normalisation and the scene vocabulary
# --------------------------------------------------------------------------

def tokenize(text: str) -> List[str]:
    t = text.lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"'s\b", "", t)
    t = re.sub(r"[_\-/]", " ", t)
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", t)


def plural(word: str) -> str:
    if re.search(r"(s|x|ch|sh)$", word):
        return word + "es"
    if re.search(r"[^aeiou]y$", word):
        return word[:-1] + "ies"
    return word + "s"


def phrase_forms(phrase: str) -> List[Tuple[str, ...]]:
    """The phrase as tokens, plus the form with its last token pluralised."""
    toks = tuple(tokenize(phrase))
    if not toks:
        return []
    return [toks, toks[:-1] + (plural(toks[-1]),)]


def room_surface(name: str) -> str:
    return name.replace("_", " ")


@dataclass
class SceneVocab:
    layout_id: str
    rooms: List[str]                              # labels.json room names
    object_types: List[str]
    objects_by_room: Dict[str, Counter]
    phrases: Dict[Tuple[str, ...], str] = field(default_factory=dict)
    function_words: set = field(default_factory=set)
    max_len: int = 1

    @classmethod
    def build(cls, labels: Dict[str, Any], all_room_names: Iterable[str],
              fcfg: Dict[str, Any]) -> "SceneVocab":
        for key in ("forbidden_entities", "generic_allowed", "function_words"):
            bad = [x for x in (fcfg.get(key) or []) if not isinstance(x, str)]
            if bad:  # YAML 1.1 turns bare on/off/yes/no into booleans
                raise ValueError(f"filter.{key} has non-string entries {bad}; quote them")
        rooms = [r["name"] for r in labels["rooms"]]
        by_room: Dict[str, Counter] = {}
        for o in labels["objects"]:
            by_room.setdefault(o["room"], Counter())[o["type"]] += 1
        types = sorted({o["type"] for o in labels["objects"]})
        v = cls(layout_id=labels["layout_id"], rooms=rooms, object_types=types,
                objects_by_room=by_room)
        room_alias = fcfg.get("room_aliases") or {}
        obj_alias = fcfg.get("object_aliases") or {}

        def add(phrase: str, cat: str, overwrite: bool) -> None:
            for f in phrase_forms(phrase):
                if overwrite or f not in v.phrases:
                    v.phrases[f] = cat

        # Order matters only for collisions: forbidden first, scene last, so a
        # phrase that is both (an alias of a scene room) ends up allowed.
        for name in set(all_room_names) | set(room_alias):
            if name not in rooms:
                add(room_surface(name), f"forbidden:room:{name}", True)
                for a in room_alias.get(name, []):
                    add(a, f"forbidden:room:{name}", True)
        for t, aliases in obj_alias.items():
            if t not in types:
                add(t, f"forbidden:object:{t}", True)
                for a in aliases:
                    add(a, f"forbidden:object:{t}", True)
        for p in fcfg.get("forbidden_entities") or []:
            add(str(p), f"forbidden:lexicon:{p}", True)
        for p in fcfg.get("generic_allowed") or []:
            add(str(p), "generic", True)
        for name in rooms:
            head = tokenize(room_surface(name))[-1]
            add(head, "generic", True)        # "the office" for manager_office
        for t in types:
            add(t, f"scene_object:{t}", True)
            for a in obj_alias.get(t, []):
                add(a, f"scene_object:{t}", True)
        for name in rooms:
            add(room_surface(name), f"scene_room:{name}", True)
            for a in room_alias.get(name, []):
                add(a, f"scene_room:{name}", True)
        v.function_words = {w for p in (fcfg.get("function_words") or [])
                            for w in tokenize(str(p))}
        v.max_len = max(len(k) for k in v.phrases)
        return v

    def scan(self, text: str) -> Tuple[List[Tuple[str, str, int]], List[str]]:
        """Longest-match scan. Returns ([(phrase, category, token_index)], oov)."""
        toks = tokenize(text)
        hits: List[Tuple[str, str, int]] = []
        oov: List[str] = []
        i = 0
        while i < len(toks):
            for n in range(min(self.max_len, len(toks) - i), 0, -1):
                key = tuple(toks[i:i + n])
                if key in self.phrases:
                    hits.append((" ".join(key), self.phrases[key], i))
                    i += n
                    break
            else:
                tok = toks[i]
                if not (tok in self.function_words or re.fullmatch(r"[\d.]+", tok)):
                    oov.append(tok)
                i += 1
        return hits, oov


def check_instruction(text: Optional[str], scene: SceneVocab, goal: Dict[str, Any],
                      fcfg: Dict[str, Any], pcfg: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic filter. Returns accepted, reject_reason and the evidence."""
    reasons: List[str] = []
    detail: Dict[str, Any] = {}
    text = (text or "").strip()
    if not text:
        return {"accepted": False, "reject_reason": "empty", "reject_reasons": ["empty"],
                "detail": {}}
    nwords = len(text.split())
    detail["words"] = nwords
    if not int(pcfg["min_words"]) <= nwords <= int(pcfg["max_words"]):
        reasons.append("length")

    hits, oov = scene.scan(text)
    detail["matched"] = [f"{p}->{c}" for p, c, _ in hits if c != "generic"]
    forbidden = [p for p, c, _ in hits if c.startswith("forbidden:")]
    if forbidden:
        reasons.append("hallucinated_entity")
        detail["forbidden_hits"] = forbidden

    # "<object> in/inside (the) <room>" where the room holds no such object.
    toks = tokenize(text)
    mism = []
    for (p1, c1, i1), (p2, c2, i2) in zip(hits, hits[1:]):
        if c1.startswith("scene_object:") and c2.startswith("scene_room:"):
            between = toks[i1 + len(p1.split()):i2]
            if between in (["in"], ["in", "the"], ["inside"], ["inside", "the"]):
                otype, room = c1.split(":", 1)[1], c2.split(":", 1)[1]
                if scene.objects_by_room.get(room, Counter())[otype] == 0:
                    mism.append(f"{otype} in {room}")
    if mism:
        reasons.append("object_room_mismatch")
        detail["object_room_mismatch"] = mism

    if oov:
        detail["oov_tokens"] = sorted(set(oov))
        if fcfg.get("strict_closed_vocab", True):
            reasons.append("out_of_vocabulary")

    cats = {c for _, c, _ in hits}
    room_ok = f"scene_room:{goal['target_room']}" in cats if goal.get("target_room") else True
    if goal.get("target_kind") == "object":
        obj_ok = f"scene_object:{goal['target_object_type']}" in cats
        goal_ok = obj_ok and (room_ok or not fcfg.get("require_goal_room_for_object_goals", True))
    else:
        goal_ok = room_ok
    if not goal_ok:
        reasons.append("goal_not_mentioned")

    reasons = [r for r in REASON_ORDER if r in reasons]
    return {"accepted": not reasons, "reject_reason": reasons[0] if reasons else None,
            "reject_reasons": reasons, "detail": detail}


# --------------------------------------------------------------------------
# Inputs: clips, episodes, layouts, keyframes
# --------------------------------------------------------------------------

def load_episodes(root: Path, manifests: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    eps: Dict[str, Dict[str, Any]] = {}
    for m in manifests:
        for line in (root / m).read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                eps[e["episode_id"]] = e
    return eps


def all_room_names(layouts_dir: Path) -> List[str]:
    names = set()
    for f in sorted(layouts_dir.glob("*/labels.json")):
        names |= {r["name"] for r in json.loads(f.read_text())["rooms"]}
    return sorted(names)


def discover_clips(clips_dir: Path) -> List[Tuple[List[Path], Dict[str, Any]]]:
    """Group record_clips.py output by EPISODE.

    record_clips.py cuts one route into consecutive ~5 s clips
    <clips_dir>/<episode_id>_cNN/ (meta.json carries episode_id and clip_index).
    An instruction describes the whole route to its goal, and most single clips
    end before the goal, so the unit labelled here is the episode: keyframes
    are sampled across all of its clips in order, and the one instruction is
    then shared by every clip of that episode.
    """
    groups: Dict[str, List[Tuple[int, Path, Dict[str, Any]]]] = {}
    for meta_path in sorted(clips_dir.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        key = meta.get("episode_id", meta_path.parent.name)
        groups.setdefault(key, []).append((int(meta.get("clip_index", 0)),
                                           meta_path.parent, meta))
    out = []
    for key, items in sorted(groups.items()):
        items.sort(key=lambda x: x[0])
        merged = dict(items[0][2])
        merged["clip_id"] = key
        merged["clip_ids"] = [m.get("clip_id", d.name) for _, d, m in items]
        out.append(([d for _, d, _ in items], merged))
    return out


def read_keyframes(videos: Sequence[Path], count: int, max_side: int) -> Tuple[List[int], List[np.ndarray], int]:
    """Uniformly spaced RGB keyframes (first and last included) across the
    concatenation of `videos`, in order."""
    import cv2
    frames = []
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(bgr)
        cap.release()
    if not frames:
        raise RuntimeError(f"could not decode any frame from {list(videos)}")
    n = len(frames)
    idx = sorted({int(round(x)) for x in np.linspace(0, n - 1, min(count, n))})
    out = []
    for i in idx:
        f = frames[i]
        h, w = f.shape[:2]
        s = min(1.0, max_side / max(h, w))
        if s < 1.0:
            f = cv2.resize(f, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        out.append(f)
    return idx, out, n


def encode_jpeg(bgr: np.ndarray, quality: int) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return buf.tobytes()


# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------

def _rdp(pts: np.ndarray, eps: float) -> np.ndarray:
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    L = float(np.hypot(*ab)) or 1e-9
    d = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / L
    k = int(np.argmax(d))
    if d[k] <= eps:
        return np.stack([a, b])
    return np.concatenate([_rdp(pts[:k + 1], eps)[:-1], _rdp(pts[k:], eps)])


def route_hint(episode: Dict[str, Any], turn_deg: float, eps_m: float = 0.3) -> List[str]:
    """Left/right turns along the A* reference path (world z up, CCW = left)."""
    pts = _rdp(np.asarray(episode["reference_path"]["waypoints_xy"], float), eps_m)
    steps: List[str] = []
    heading = float(episode["start"]["yaw_rad"])
    for a, b in zip(pts[:-1], pts[1:]):
        seg = b - a
        dist = float(np.hypot(*seg))
        if dist < 0.2:
            continue
        h = math.atan2(seg[1], seg[0])
        dturn = math.degrees(math.atan2(math.sin(h - heading), math.cos(h - heading)))
        if abs(dturn) > 150:
            steps.append("turn around")
        elif abs(dturn) > turn_deg:
            steps.append("turn left" if dturn > 0 else "turn right")
        steps.append(f"go straight about {dist:.1f} m")
        heading = h
    return steps


SYSTEM_PROMPT = (
    "You write navigation instructions for a robot, in the style of the R2R "
    "dataset: one short paragraph in the second person that mentions visible "
    "landmarks, every turn, and a clear stop condition. You may ONLY name rooms "
    "and objects from the scene list you are given, plus generic architecture "
    "(corridor, hallway, door, doorway, wall, floor). Never name any other "
    "object, furniture, room, colour-coded sign or feature, even if you think "
    "you see it. Do not describe colours, materials or textures (floors, "
    "walls): the video will be re-rendered with different appearance. "
    "Do not use measurements in metres. Output the instruction "
    "text only: no title, no quotes, no explanation."
)


def build_user_prompt(meta: Dict[str, Any], episode: Dict[str, Any], scene: SceneVocab,
                      n_images: int, pcfg: Dict[str, Any]) -> str:
    g = episode["goal"]
    rooms = ", ".join(room_surface(r) for r in scene.rooms)
    obj_lines = []
    for room in scene.rooms:
        c = scene.objects_by_room.get(room)
        if c:
            obj_lines.append(f"  - in the {room_surface(room)}: " +
                             ", ".join(f"{n} {t}{'s' if n > 1 else ''}" for t, n in sorted(c.items())))
    start_room = episode["start"].get("room")
    if g["target_kind"] == "object":
        goal = (f"stop next to the {g['target_object_type']} in the "
                f"{room_surface(g['target_room'])}")
    else:
        goal = f"stop inside the {room_surface(g['target_room'])}"
    lines = [
        f"The {n_images} images are keyframes, in time order, from the robot's "
        "head camera while it walks the route below.",
        "",
        "Scene (complete list -- nothing else exists):",
        f"- rooms off one straight corridor: {rooms}",
        "- objects:" if obj_lines else "- objects: none",
        *obj_lines,
        "",
        f"Start: {'the corridor' if start_room in (None, 'corridor') else 'inside the ' + room_surface(start_room)}.",
        f"Goal: {goal}.",
    ]
    if pcfg.get("include_route_hint", True):
        hint = route_hint(episode, float(pcfg["turn_threshold_deg"]))
        lines.append("Route (ground truth): " + "; ".join(hint) + "; then " + goal + ".")
    if meta.get("termination") not in (None, "goal"):
        lines.append("The video covers only the first part of the route; describe "
                     "the whole route anyway, using the images for the beginning.")
    lines += [
        "",
        f"Write ONE instruction of {pcfg['min_words']}-{pcfg['max_words']} words. "
        f"It must name the goal ({goal.replace('stop ', '')}). Only use room and "
        "object names from the scene list.",
    ]
    return "\n".join(lines)


def prompt_hash(system: str, user: str, image_bytes: Sequence[bytes], vcfg: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    payload = {"system": system, "user": user, "model": vcfg["model"],
               "images": [hashlib.sha256(b).hexdigest() for b in image_bytes]}
    h.update(json.dumps(payload, sort_keys=True).encode())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------
# Model call (OpenAI-compatible API of the VLM repo's vLLM service)
# --------------------------------------------------------------------------

def resolve_api_key(vcfg: Dict[str, Any]) -> str:
    """Same order as vlm repo client/qwen_cli.py:75-80."""
    v = os.getenv(vcfg.get("api_key_env") or "QWEN_API_KEY")
    if v:
        return v
    env_file = Path(vcfg.get("env_file") or "")
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            if line.strip().startswith("API_KEYS="):
                keys = line.split("=", 1)[1].strip()
                if keys:
                    return keys.split(",")[0].strip()
    return "EMPTY"


def gpu_free_gb() -> Optional[float]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
        used, total = (float(x) for x in out.splitlines()[0].split(","))
        return (total - used) / 1024.0
    except Exception:  # noqa: BLE001
        return None


class VLMClient:
    def __init__(self, vcfg: Dict[str, Any], seed: int) -> None:
        from openai import OpenAI
        self.cfg = vcfg
        self.seed = seed
        self.client = OpenAI(base_url=vcfg["base_url"], api_key=resolve_api_key(vcfg),
                             timeout=float(vcfg["timeout_s"]))

    def check_ready(self) -> List[str]:
        return [m.id for m in self.client.models.list().data]

    def generate(self, system: str, user: str, jpegs: Sequence[bytes]) -> str:
        content: List[Dict[str, Any]] = [
            {"type": "image_url",
             "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
            for b in jpegs]
        content.append({"type": "text", "text": user})
        c = self.cfg
        r = self.client.chat.completions.create(
            model=c["model"],
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": content}],
            max_tokens=int(c["max_tokens"]), temperature=float(c["temperature"]),
            top_p=float(c["top_p"]), presence_penalty=float(c["presence_penalty"]),
            seed=self.seed,
            extra_body={"top_k": int(c["top_k"]),
                        "chat_template_kwargs": {"enable_thinking": bool(c["enable_thinking"])}},
        )
        return r.choices[0].message.content or ""


def clean_output(text: str) -> str:
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    t = re.sub(r"^(instruction\s*:\s*)", "", t, flags=re.I).strip()
    t = " ".join(t.split())
    if len(t) >= 2 and t[0] in "\"'“" and t[-1] in "\"'”":
        t = t[1:-1].strip()
    return t


# --------------------------------------------------------------------------
# Self-test: filter only, canned instructions, real labels
# --------------------------------------------------------------------------

SELF_TEST = [
    # (layout_id, goal, instruction, expected_accepted, expected_reason)
    ("office_seed0", {"target_kind": "room", "target_room": "manager_office"},
     "Walk straight down the corridor past the doorways on both sides, then turn "
     "left through the door into the manager office and stop inside it.", True, None),
    ("office_seed0", {"target_kind": "room", "target_room": "manager_office"},
     "Walk down the hallway past the printer and the sofa, then turn left into "
     "the manager's office and stop by the window.", False, "hallucinated_entity"),
    ("office_seed0", {"target_kind": "room", "target_room": "manager_office"},
     "Go along the corridor past the reception, then turn left into the manager "
     "office and stop.", False, "hallucinated_entity"),
    ("office_seed0", {"target_kind": "room", "target_room": "kitchen"},
     "Walk along the corridor and turn left at the second door, then stop just "
     "inside that room.", False, "goal_not_mentioned"),
    ("office_seed0", {"target_kind": "room", "target_room": "kitchen"},
     "Walk along the corridor past the glowing aquarium and enter the kitchen.",
     False, "out_of_vocabulary"),
    ("office_seed1", {"target_kind": "object", "target_room": "open_office",
                      "target_object_type": "cabinet"},
     "Head down the corridor, turn right into the open office and stop next to "
     "the cabinet.", True, None),
    # seed0's kitchen holds desks only, so "cabinet in the kitchen" is false.
    ("office_seed0", {"target_kind": "object", "target_room": "manager_office",
                      "target_object_type": "cabinet"},
     "Walk down the corridor into the manager office and stop next to the "
     "cabinet in the kitchen.", False, "object_room_mismatch"),
]


def run_self_test(root: Path, cfg: Dict[str, Any]) -> Tuple[bool, List[Dict[str, Any]]]:
    layouts = root / cfg["layouts_dir"]
    rooms_all = all_room_names(layouts)
    rows, ok_all = [], True
    for layout_id, goal, text, exp_ok, exp_reason in SELF_TEST:
        labels = json.loads((layouts / layout_id / "labels.json").read_text())
        scene = SceneVocab.build(labels, rooms_all, cfg["filter"])
        res = check_instruction(text, scene, goal, cfg["filter"], cfg["prompt"])
        ok = res["accepted"] == exp_ok and res["reject_reason"] == exp_reason
        ok_all &= ok
        rows.append({"layout_id": layout_id, "goal": goal, "instruction": text,
                     "expected": {"accepted": exp_ok, "reject_reason": exp_reason},
                     **res, "pass": ok})
    return ok_all, rows


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    root = repo_root()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=root / "configs" / "stage2_relabel.yaml")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--dry-run", action="store_true",
                   help="build and print prompts + inputs; never call the model")
    p.add_argument("--mock-responses", type=Path, default=None,
                   help="YAML {clip_id: instruction}; used instead of the model "
                        "(pipeline/filter evidence only)")
    p.add_argument("--self-test", action="store_true",
                   help="run the filter on canned instructions and exit")
    p.add_argument("--clips-dir", type=Path, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--results-root", type=Path, default=root / "results")
    p.add_argument("--repo-root", type=Path, default=root)
    return p.parse_args(argv)


def summarise(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    judged = [r for r in records if r["accepted"] is not None]
    rej = [r for r in judged if not r["accepted"]]
    primary = Counter(r["reject_reason"] for r in rej)
    anyr = Counter(x for r in rej for x in r["reject_reasons"])
    n = len(judged)
    return {
        "clips": len(records), "judged": n,
        "accepted": n - len(rej), "rejected": len(rej),
        "rejection_rate": round(len(rej) / n, 4) if n else None,
        "by_primary_reason": {k: {"count": primary[k],
                                  "rate": round(primary[k] / n, 4) if n else None}
                              for k in REASON_ORDER if primary[k]},
        "by_any_reason": {k: anyr[k] for k in REASON_ORDER if anyr[k]},
        "oov_tokens": Counter(t for r in records
                              for t in r.get("filter_detail", {}).get("oov_tokens", [])).most_common(),
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else int(cfg["seed"])
    root = Path(args.repo_root)

    if args.self_test:
        ctx = RunContext.open(results_root=args.results_root,
                              subdir=cfg["results_subdir"] + "_selftest", seed=seed,
                              config=cfg, config_path=args.config, root=root)
        ok, rows = run_self_test(root, cfg)
        ctx.write_json("self_test.json", {"passed": ok, "cases": rows})
        for r in rows:
            print(f"[{'PASS' if r['pass'] else 'FAIL'}] {r['layout_id']} "
                  f"accepted={r['accepted']} reason={r['reject_reason']}")
            print(f"       \"{r['instruction']}\"")
            d = r["detail"]
            print(f"       matched={d.get('matched')} forbidden={d.get('forbidden_hits')} "
                  f"oov={d.get('oov_tokens')} mismatch={d.get('object_room_mismatch')}")
        print(f"\nSELF-TEST: {'PASSED' if ok else 'FAILED'}  ({ctx.run_dir})")
        print(ctx.revision_line())
        return 0 if ok else 1

    clips_dir = args.clips_dir if args.clips_dir else root / cfg["clips_dir"]
    clips = discover_clips(clips_dir)
    if args.limit:
        clips = clips[: args.limit]
    if not clips:
        print(f"no clips (*/meta.json) under {clips_dir}", file=sys.stderr)
        return 2
    episodes = load_episodes(root, cfg["manifests"])
    layouts = root / cfg["layouts_dir"]
    rooms_all = all_room_names(layouts)
    mocks = (yaml.safe_load(args.mock_responses.read_text()) or {}) if args.mock_responses else None
    mode = "mock" if mocks is not None else ("dry_run" if args.dry_run else "vlm")

    vcfg, pcfg, fcfg, kcfg = cfg["vlm"], cfg["prompt"], cfg["filter"], cfg["keyframes"]
    client: Optional[VLMClient] = None
    model_name = vcfg["model"]
    if mode == "vlm":
        free = gpu_free_gb()
        print(f"GPU free: {free:.1f} GB" if free is not None else "GPU free: unknown")
        client = VLMClient(vcfg, seed)
        try:
            served = client.check_ready()
        except Exception as e:  # noqa: BLE001
            print(f"VLM service not reachable at {vcfg['base_url']}: {e}\n"
                  "Start it from the VLM repo (scripts/start_all.sh; ~86 GB VRAM at "
                  "GPU_MEMORY_UTILIZATION=0.90) or rerun with --dry-run.", file=sys.stderr)
            return 3
        if model_name not in served:
            print(f"model {model_name!r} not served; served: {served}", file=sys.stderr)
            return 3
    elif mode == "mock":
        model_name = f"mock:{args.mock_responses.name}"

    ctx = RunContext.open(results_root=args.results_root, subdir=cfg["results_subdir"],
                          seed=seed, config=cfg, config_path=args.config, root=root,
                          extra={"clips_dir": str(clips_dir), "mode": mode,
                                 "all_room_names": rooms_all,
                                 "mock_responses": str(args.mock_responses) if mocks is not None else None,
                                 "clips": [m["clip_id"] for _, m in clips]})

    records: List[Dict[str, Any]] = []
    for clip_dirs, meta in clips:
        clip_id = meta["clip_id"]
        ep = episodes.get(meta["episode_id"])
        if ep is None:
            print(f"  {clip_id}: episode {meta['episode_id']} not in manifests; skipped")
            continue
        layout_id = meta.get("layout_id") or ep["layout_id"]
        labels = json.loads((layouts / layout_id / "labels.json").read_text())
        scene = SceneVocab.build(labels, rooms_all, fcfg)

        idx, frames, n_frames = read_keyframes([d / cfg["video_name"] for d in clip_dirs],
                                               int(kcfg["count"]), int(kcfg["max_side_px"]))
        jpegs = [encode_jpeg(f, int(kcfg["jpeg_quality"])) for f in frames]
        user = build_user_prompt(meta, ep, scene, len(jpegs), pcfg)
        ph = prompt_hash(SYSTEM_PROMPT, user, jpegs, vcfg)

        kdir = ctx.path("keyframes") / clip_id
        kdir.mkdir(parents=True, exist_ok=True)
        for i, b in zip(idx, jpegs):
            (kdir / f"frame_{i:04d}.jpg").write_bytes(b)
        (ctx.path("prompts")).mkdir(exist_ok=True)
        ctx.write_text(f"prompts/{clip_id}.txt",
                       f"### SYSTEM\n{SYSTEM_PROMPT}\n\n### USER (after {len(jpegs)} images)\n{user}\n")

        if mode in ("dry_run", "mock"):
            print("=" * 78)
            print(f"clip {clip_id}  episode {ep['episode_id']}  layout {layout_id}  "
                  f"prompt_hash {ph}")
            print(f"videos {[d.name for d in clip_dirs]}: {n_frames} frames; keyframes {idx}")
            for i, b, f in zip(idx, jpegs, frames):
                print(f"  image frame {i:4d}  {f.shape[1]}x{f.shape[0]}  {len(b)} B  "
                      f"sha256 {hashlib.sha256(b).hexdigest()[:12]}")
            print("--- SYSTEM ---\n" + SYSTEM_PROMPT)
            print("--- USER (text after the images) ---\n" + user)

        if mode == "dry_run":
            instr, res = None, {"accepted": None, "reject_reason": "dry_run",
                                "reject_reasons": [], "detail": {}}
        else:
            raw = mocks.get(clip_id, "") if mode == "mock" else client.generate(SYSTEM_PROMPT, user, jpegs)
            instr = clean_output(raw)
            res = check_instruction(instr, scene, ep["goal"], fcfg, pcfg)
        rec = {"clip_id": clip_id, "clip_ids": meta["clip_ids"],
               "episode_id": ep["episode_id"], "layout_id": layout_id,
               "instruction": instr, "accepted": res["accepted"],
               "reject_reason": res["reject_reason"], "model": model_name,
               "prompt_hash": ph,
               # extras, for auditing the filter
               "reject_reasons": res["reject_reasons"], "filter_detail": res["detail"],
               "goal": ep["goal"], "template_instruction": ep["instruction"],
               "keyframe_indices": idx, "seed": seed}
        records.append(rec)
        if mode != "dry_run":
            print(f"--- OUTPUT ({model_name}) ---\n{instr}")
            print(f"--- FILTER --- accepted={res['accepted']} reason={res['reject_reason']} "
                  f"all={res['reject_reasons']}\n    {json.dumps(res['detail'])}")

    with ctx.path("relabel.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    summary = summarise(records)
    summary["mode"] = mode
    summary["model"] = model_name
    ctx.write_json("summary.json", summary)
    md = ["# Stage 2 step 5 — instruction relabelling", "", ctx.revision_line(),
          f"run: `{ctx.run_dir.name}`  seed: {seed}  mode: {mode}  model: {model_name}", "",
          f"clips {summary['clips']}, judged {summary['judged']}, accepted "
          f"{summary['accepted']}, rejected {summary['rejected']}, rejection rate "
          f"{summary['rejection_rate']}", "",
          "| primary reason | count | rate |", "|---|---|---|"]
    for k, v in summary["by_primary_reason"].items():
        md.append(f"| {k} | {v['count']} | {v['rate']} |")
    md += ["", "| clip | accepted | reason | instruction |", "|---|---|---|---|"]
    for r in records:
        md.append(f"| {r['clip_id']} | {r['accepted']} | {r['reject_reason']} | {r['instruction']} |")
    ctx.write_text("summary.md", "\n".join(md) + "\n")
    print("=" * 78)
    print(json.dumps({k: v for k, v in summary.items() if k != "oov_tokens"}, indent=2))
    print(f"results: {ctx.run_dir}")
    print(ctx.revision_line())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
