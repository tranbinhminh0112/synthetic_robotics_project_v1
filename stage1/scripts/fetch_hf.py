#!/usr/bin/env python3
"""Download one Hugging Face repo into a local dir, skipping files that are already complete.

A local file counts as complete when its size matches the remote size. Files are selected
with --include/--exclude (glob or directory prefix) and optionally capped with --max-gb,
which picks whole files smallest-first until the budget is used (a partial zip is useless).
"""
import argparse
import fnmatch
import os
import shutil
import sys

from huggingface_hub import HfApi, hf_hub_download

GB = 1e9


def split(value):
    return [p.strip() for p in (value or "").split(",") if p.strip()]


def matches(path, patterns):
    return any(fnmatch.fnmatch(path, p) or path.startswith(p.rstrip("/") + "/") for p in patterns)


def is_complete(dest, path, size):
    local = os.path.join(dest, path)
    return os.path.isfile(local) and os.path.getsize(local) == size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--type", default="model", choices=["model", "dataset"])
    ap.add_argument("--revision", default=None)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--include", default="")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--max-gb", default="", help="Empty = no limit; 0 = download nothing.")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--dry-run", action="store_true", help="Only print the plan.")
    args = ap.parse_args()

    info = HfApi().repo_info(args.repo, repo_type=args.type, revision=args.revision or None,
                             files_metadata=True)
    files = [(s.rfilename, s.size or 0) for s in info.siblings]
    if split(args.include):
        files = [f for f in files if matches(f[0], split(args.include))]
    if split(args.exclude):
        files = [f for f in files if not matches(f[0], split(args.exclude))]

    if args.max_gb != "":
        budget, chosen, used = float(args.max_gb) * GB, [], 0
        for path, size in sorted(files, key=lambda f: f[1]):
            if used + size <= budget:
                chosen.append((path, size))
                used += size
            else:
                print(f"  [sample] not selected (over {args.max_gb} GB budget): {path} ({size / GB:.2f} GB)")
        files = chosen

    present = [f for f in files if is_complete(args.dest, *f)]
    missing = [f for f in files if f not in present]
    need = sum(s for _, s in missing)
    print(f"[{args.label}] {args.repo}@{info.sha[:7]}: {len(files)} files selected, "
          f"{len(present)} already complete (skip), {len(missing)} to download ({need / GB:.2f} GB)")

    if args.dry_run:
        for path, size in missing:
            print(f"  [dry-run] would download {path} ({size / GB:.2f} GB)")
        return
    os.makedirs(args.dest, exist_ok=True)
    free = shutil.disk_usage(args.dest).free
    if need > free:
        sys.exit(f"[{args.label}] Not enough disk: need {need / GB:.1f} GB, free {free / GB:.1f} GB")

    for i, (path, size) in enumerate(missing, 1):
        print(f"[{args.label}] ({i}/{len(missing)}) {path} ({size / GB:.2f} GB)")
        hf_hub_download(args.repo, path, repo_type=args.type, revision=info.sha, local_dir=args.dest)

    bad = [p for p, s in files if not is_complete(args.dest, p, s)]
    if bad:
        sys.exit(f"[{args.label}] Incomplete after download: {', '.join(bad)}")
    print(f"[{args.label}] OK: all {len(files)} selected files complete in {args.dest}")

    if args.manifest:
        with open(args.manifest, "a") as fh:
            fh.write(f"{args.label}={args.repo}@{info.sha} files={len(files)} "
                     f"bytes={sum(s for _, s in files)}\n")


if __name__ == "__main__":
    main()
