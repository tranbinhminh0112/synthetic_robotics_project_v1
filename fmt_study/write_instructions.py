#!/usr/bin/env python
"""Format study, Stage 2b: two R2R-style instructions per route with local Qwen.

Inputs per route: its keyframes (rendered from the scan), the house's room
names and object categories (from the .house file), the true turn sequence of
the route, and five R2R TRAIN instructions (other houses) as style examples.
Filter: an instruction is rejected and regenerated (up to `max_attempts`) when
it names a room type absent from the house, an object from the forbidden
lexicon that the house does not contain, or omits the goal room.
Runs in the vlm_inference_qwen3.8 venv against its vLLM server (port 8001),
using the same OpenAI-compatible call as stage2/relabel_instructions.py.

    <qwen venv>/bin/python fmt_study/write_instructions.py --config configs/fmt_study/instructions.yaml --seed 0
"""
from __future__ import annotations

import argparse, base64, gzip, json, math, os, random, re, sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from g1_vln.common.provenance import RunContext  # noqa: E402

SYSTEM = ("You write navigation instructions for a robot, in the style of the R2R dataset: "
          "one or two sentences in the second person that mention visible landmarks, the turns, "
          "and a clear stop condition. Name ONLY rooms and objects from the lists you are given. "
          "Do not use measurements. Output the instruction text only.")


def turn_words(waypoints, thresh_deg):
    hs = [math.atan2(-(b[0] - a[0]), -(b[2] - a[2])) for a, b in zip(waypoints, waypoints[1:])
          if math.dist((a[0], a[2]), (b[0], b[2])) > 0.3]
    out = []
    for h0, h1 in zip(hs, hs[1:]):
        d = math.degrees(math.atan2(math.sin(h1 - h0), math.cos(h1 - h0)))
        if abs(d) >= thresh_deg:
            out.append("turn left" if d > 0 else "turn right")
    return out or ["go straight"]


def words(text):
    return re.findall(r"[a-z]+", text.lower().replace("_", " "))


def check(text, vocab, cfg, goal_room):
    t = " " + " ".join(words(text)) + " "
    rooms_present = {r.lower() for r in vocab["rooms"]}
    reasons = []
    for r in cfg["all_room_names"]:
        if r not in rooms_present and f" {r} " in t and not any(f" {p} " in t and r in p for p in rooms_present):
            reasons.append(f"room:{r}")
    present = set()
    for c in vocab["object_categories"]:
        present.update(cfg["aliases"].get(c, [c.replace("_", " ")]))
    for noun in cfg["forbidden_objects"]:
        if noun not in present and re.search(rf"\b{noun}s?\b", t):
            reasons.append(f"object:{noun}")
    if goal_room and goal_room.lower() not in t and not any(
            al in t for al in cfg["room_aliases"].get(goal_room, [])):
        reasons.append("goal_room_missing")
    if not (int(cfg["min_words"]) <= len(words(text)) <= int(cfg["max_words"])):
        reasons.append("length")
    return reasons


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "fmt_study" / "instructions.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--routes-dir", type=Path, default=None, help="override routes_dir")
    p.add_argument("--results-root", type=Path, default=ROOT / "results")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    rdir = a.routes_dir or ROOT / cfg["routes_dir"]
    routes = json.loads((rdir / "routes.json").read_text())
    vocab = json.loads((rdir / "scene_vocab.json").read_text())
    rng = random.Random(a.seed)
    train = json.load(gzip.open(ROOT / cfg["style_examples_from"]))["episodes"]
    examples = [e["instruction"]["instruction_text"].strip() for e in rng.sample(train, 5)]

    from openai import OpenAI
    env = dict(l.split("=", 1) for l in Path(cfg["vlm_env_file"]).read_text().splitlines()
               if "=" in l and not l.startswith("#"))
    client = OpenAI(base_url=cfg["base_url"], api_key=env.get("VLLM_API_KEY", "EMPTY"))
    ctx = RunContext.open(results_root=a.results_root, subdir=cfg["results_subdir"], seed=a.seed,
                          config=cfg, config_path=a.config, root=ROOT, extra={"routes": len(routes)})
    objects = sorted(c.replace("_", " ") for c in vocab["object_categories"]
                     if c not in cfg["structural_categories"])
    log = []
    for r in routes:
        turns = turn_words(r["waypoints"], float(cfg["turn_threshold_deg"]))
        user = ("Rooms in this house: " + ", ".join(vocab["rooms"]) + ".\n"
                "Objects in this house: " + ", ".join(objects) + ".\n"
                f"The robot starts in the {r['start_room']} and must stop in the {r['goal_room']}. "
                f"The route in order: {', '.join(turns)}. The images are views along the route, in order.\n"
                "Style examples (other houses):\n- " + "\n- ".join(examples) +
                "\nWrite ONE instruction for this route.")
        imgs = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                 base64.b64encode((ROOT / k).read_bytes()).decode()}} for k in r["keyframes"]]
        r["instructions"], attempts = [], []
        for n in range(int(cfg["max_attempts"])):
            if len(r["instructions"]) >= int(cfg["per_route"]):
                break
            resp = client.chat.completions.create(
                model=cfg["model"], temperature=float(cfg["temperature"]), max_tokens=120,
                seed=a.seed * 1000 + n,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": imgs + [{"type": "text", "text": user}]}],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            text = resp.choices[0].message.content.strip().strip('"')
            why = check(text, vocab, cfg, r["goal_room"])
            attempts.append({"text": text, "rejected": why})
            if not why and text not in r["instructions"]:
                r["instructions"].append(text)
        log.append({"id": r["id"], "accepted": r["instructions"], "attempts": attempts})
        print(f"{r['id']} ({r['start_room']} -> {r['goal_room']}, {len(attempts)} attempts)")
        for x in attempts:
            print(f"   {'OK ' if not x['rejected'] else 'REJ'} {x['text']}" + (f"  {x['rejected']}" if x['rejected'] else ""))
    (rdir / "routes.json").write_text(json.dumps(routes, indent=1))
    total = sum(len(x["attempts"]) for x in log); acc = sum(len(x["accepted"]) for x in log)
    ctx.write_json("instructions_log.json", {"style_examples": examples, "routes": log,
                                             "attempts": total, "accepted": acc})
    print(f"\naccepted {acc}/{len(routes) * int(cfg['per_route'])} needed; {total} generations "
          f"({total - acc} rejected)\n{ctx.revision_line()}")
    return 0 if all(len(r["instructions"]) == int(cfg["per_route"]) for r in routes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
