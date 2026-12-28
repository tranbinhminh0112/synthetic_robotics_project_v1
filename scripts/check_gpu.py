#!/usr/bin/env python
"""Step 1.0 gate: prove PyTorch runs on this Blackwell GPU.

Prints the torch version, cuda availability, the compute capability and a timed
bf16 4096x4096 matmul, then writes the same facts under results/ together with
the commit hash and the config that produced them (project rule 3).

The matmul is also checked against an fp32 reference: a kernel that returns
garbage without raising is a failure mode this gate has to catch, and "it did
not crash" would not catch it.

Exit code is 0 only if every gate check passed.

    python scripts/check_gpu.py --config configs/check_gpu.yaml --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from g1_vln.common.provenance import RunContext, repo_root  # noqa: E402

import torch  # noqa: E402

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def parse_args(argv=None) -> argparse.Namespace:
    root = repo_root()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=root / "configs" / "check_gpu.yaml",
                   help="YAML config holding every parameter of the check")
    p.add_argument("--seed", type=int, default=None,
                   help="override the seed in the config")
    p.add_argument("--results-root", type=Path, default=root / "results",
                   help="directory the timestamped run folder is created under")
    p.add_argument("--repo-root", type=Path, default=root,
                   help="repository whose revision is stamped on the result")
    return p.parse_args(argv)


def benchmark_matmul(cfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Time a square matmul and compare it against an fp32 reference on the same inputs."""
    n = int(cfg["size"])
    dtype = DTYPES[cfg["dtype"]]
    warmup = int(cfg.get("warmup_iters", 0))
    iters = int(cfg.get("timed_iters", 1))

    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)

    for _ in range(warmup):
        a @ b
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        c = a @ b
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    per_iter = elapsed / iters
    flops = 2.0 * n ** 3  # one multiply-add per output element along the k axis

    # Reference on the same operands, accumulated in fp32.
    ref = a.float() @ b.float()
    err = (c.float() - ref).abs()
    denom = ref.abs().mean().item()
    rel_err = (err.mean().item() / denom) if denom > 0 else float("inf")

    return {
        "size": n,
        "dtype": cfg["dtype"],
        "warmup_iters": warmup,
        "timed_iters": iters,
        "total_s": elapsed,
        "per_iter_s": per_iter,
        "tflops": flops / per_iter / 1e12,
        "output_shape": list(c.shape),
        "all_finite": bool(torch.isfinite(c).all().item()),
        "mean_abs_output": c.float().abs().mean().item(),
        "mean_rel_error_vs_fp32": rel_err,
        "max_abs_error_vs_fp32": err.max().item(),
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else int(cfg["seed"])

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    available = torch.cuda.is_available()
    report: Dict[str, Any] = {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": available,
        "device_count": torch.cuda.device_count() if available else 0,
    }

    checks = {}
    expected_cap = tuple(cfg["expect"]["compute_capability"])

    print("torch version        : {}".format(report["torch_version"]))
    print("torch built for CUDA : {}".format(report["torch_cuda_version"]))
    print("cuda available       : {}".format(available))

    if not available:
        report["error"] = "torch.cuda.is_available() is False"
        checks["cuda_available"] = False
        print("\nFAIL: no CUDA device visible to this process.")
        print("      Run from a terminal that can see /dev/nvidia* (check `nvidia-smi`).")
    else:
        checks["cuda_available"] = True
        device = torch.device(cfg.get("device", "cuda"))
        cap = torch.cuda.get_device_capability(device)
        props = torch.cuda.get_device_properties(device)
        report.update({
            "device_name": props.name,
            "compute_capability": list(cap),
            "total_memory_gib": props.total_memory / 1024 ** 3,
            "multi_processor_count": props.multi_processor_count,
            "driver_cuda_version": torch.version.cuda,
        })
        print("device               : {}".format(props.name))
        print("compute capability   : {}".format(tuple(cap)))
        print("device memory        : {:.1f} GiB".format(report["total_memory_gib"]))

        checks["compute_capability"] = tuple(cap) == expected_cap
        if not checks["compute_capability"]:
            print("  expected {} from config, got {}".format(expected_cap, tuple(cap)))

        mm = benchmark_matmul(cfg["matmul"], device)
        report["matmul"] = mm
        print()
        print("matmul               : {n}x{n} {d}, {i} iters after {w} warmup".format(
            n=mm["size"], d=mm["dtype"], i=mm["timed_iters"], w=mm["warmup_iters"]))
        print("  time per iter      : {:.4f} s".format(mm["per_iter_s"]))
        print("  throughput         : {:.1f} TFLOP/s".format(mm["tflops"]))
        print("  output             : shape {}, all finite = {}, mean |x| = {:.4f}".format(
            mm["output_shape"], mm["all_finite"], mm["mean_abs_output"]))
        print("  vs fp32 reference  : mean rel err = {:.2e}, max abs err = {:.3f}".format(
            mm["mean_rel_error_vs_fp32"], mm["max_abs_error_vs_fp32"]))

        tol = float(cfg["tolerance"]["max_relative_error"])
        checks["matmul_finite"] = mm["all_finite"]
        checks["matmul_matches_fp32"] = mm["mean_rel_error_vs_fp32"] <= tol
        report["matmul"]["tolerance_used"] = tol

    passed = all(checks.values())
    report["checks"] = checks
    report["gate_passed"] = passed
    report["seed"] = seed

    ctx = RunContext.open(
        results_root=args.results_root,
        subdir=cfg["results_subdir"],
        seed=seed,
        config=cfg,
        config_path=args.config,
        root=args.repo_root,
    )
    ctx.write_json("gpu_check.json", report)

    lines = ["# Step 1.0 — GPU check", "", ctx.revision_line(),
             "run: `{}`".format(ctx.run_dir.name), "seed: {}".format(seed),
             "env: `{}` (python {})".format(ctx.env["env_name"], ctx.env["python_version"]),
             "config: `{}`".format(args.config), "",
             "| check | result |", "|---|---|"]
    for name, ok in checks.items():
        lines.append("| {} | {} |".format(name, "PASS" if ok else "FAIL"))
    lines += ["", "```", json.dumps(report, indent=2), "```", ""]
    ctx.write_text("report.md", "\n".join(lines))

    print()
    for name, ok in checks.items():
        print("  [{}] {}".format("PASS" if ok else "FAIL", name))
    print()
    print("GATE: {}".format("PASSED" if passed else "FAILED"))
    print("results: {}".format(ctx.run_dir))
    print(ctx.revision_line())
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
