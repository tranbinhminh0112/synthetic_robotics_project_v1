#!/usr/bin/env python
"""Step 1.4: confirm the frozen test manifest has not changed.

The test set is frozen from Step 1.4 onward. This compares the manifest's
SHA256 with the digest recorded beside it and fails loudly on any difference,
so a benchmark number can never be quoted against a test set that moved.

    envs/vln-base/bin/python scripts/verify_manifest.py --config configs/episodes.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from g1_vln.common.provenance import git_revision, repo_root  # noqa: E402


def sha256_of(path: Path) -> str:
  h = hashlib.sha256()
  h.update(path.read_bytes())
  return h.hexdigest()


def parse_args(argv=None) -> argparse.Namespace:
  root = repo_root()
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--config", type=Path, default=root / "configs" / "episodes.yaml")
  p.add_argument("--seed", type=int, default=None,
                 help="accepted for interface consistency; the check is "
                      "deterministic and does not use it")
  p.add_argument("--manifest", type=Path, default=None)
  p.add_argument("--expected-sha256", type=str, default=None,
                 help="override the digest file, e.g. the value recorded in NOTES")
  p.add_argument("--repo-root", type=Path, default=root)
  p.add_argument("--json", action="store_true", help="print the result as JSON")
  return p.parse_args(argv)


def main(argv=None) -> int:
  args = parse_args(argv)
  cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
  root = Path(args.repo_root)
  manifest = args.manifest or (root / cfg["out_dir"] / "manifest_test.jsonl")
  digest_file = manifest.with_suffix(".sha256")

  problems: List[str] = []
  if not manifest.is_file():
    problems.append(f"manifest missing: {manifest}")
    actual = None
  else:
    actual = sha256_of(manifest)

  expected = args.expected_sha256
  if expected is None:
    if digest_file.is_file():
      expected = digest_file.read_text(encoding="utf-8").split()[0]
    else:
      problems.append(
        f"no recorded digest at {digest_file}; the test set was never frozen")

  rows: List[Dict[str, Any]] = []
  if manifest.is_file():
    for i, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
      if not line.strip():
        continue
      try:
        rows.append(json.loads(line))
      except json.JSONDecodeError as exc:
        problems.append(f"line {i} is not valid JSON: {exc}")

  if expected and actual and expected != actual:
    problems.append(
      "TEST SET CHANGED.\n"
      f"  recorded: {expected}\n"
      f"  actual:   {actual}\n"
      "  Any result measured against this file is not comparable with earlier\n"
      "  ones. Either restore the manifest, or re-freeze deliberately with\n"
      "  `episodes/generate_episodes.py --freeze` and record the new digest.")

  ok = not problems
  result = {
    "ok": ok, "manifest": str(manifest), "episodes": len(rows),
    "sha256_actual": actual, "sha256_expected": expected,
    "instructions_hand_edited": sum(
      1 for r in rows if r.get("instruction_source") == "hand_edited"),
    "git": git_revision(root), "problems": problems,
  }

  if args.json:
    print(json.dumps(result, indent=2))
  else:
    print(f"manifest  : {manifest}")
    print(f"episodes  : {len(rows)}")
    print(f"sha256    : {actual}")
    print(f"recorded  : {expected}")
    print(f"hand-edited instructions: {result['instructions_hand_edited']}/{len(rows)}")
    print()
    for p in problems:
      print(f"  [FAIL] {p}")
    print("FROZEN TEST SET: " + ("OK" if ok else "MISMATCH"))
  return 0 if ok else 1


if __name__ == "__main__":
  raise SystemExit(main())
