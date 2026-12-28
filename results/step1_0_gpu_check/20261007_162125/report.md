# Step 1.0 — GPU check

commit: c57549e4031b (main, dirty)
run: `20261007_162125`
seed: 1
env: `vln-base` (python 3.10.22)
config: `/home/ubuntu/github/robotics project/configs/check_gpu.yaml`

| check | result |
|---|---|
| cuda_available | PASS |
| compute_capability | PASS |
| matmul_finite | PASS |
| matmul_matches_fp32 | PASS |

```
{
  "torch_version": "2.11.0+cu128",
  "torch_cuda_version": "12.8",
  "cudnn_version": 91900,
  "cuda_available": true,
  "device_count": 1,
  "device_name": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
  "compute_capability": [
    12,
    0
  ],
  "total_memory_gib": 94.97021484375,
  "multi_processor_count": 188,
  "driver_cuda_version": "12.8",
  "matmul": {
    "size": 4096,
    "dtype": "bfloat16",
    "warmup_iters": 5,
    "timed_iters": 20,
    "total_s": 0.009102680982323363,
    "per_iter_s": 0.00045513404911616816,
    "tflops": 301.97466820795944,
    "output_shape": [
      4096,
      4096
    ],
    "all_finite": true,
    "mean_abs_output": 51.05864715576172,
    "mean_rel_error_vs_fp32": 0.0014088998317645402,
    "max_abs_error_vs_fp32": 1.000518798828125,
    "tolerance_used": 0.02
  },
  "checks": {
    "cuda_available": true,
    "compute_capability": true,
    "matmul_finite": true,
    "matmul_matches_fp32": true
  },
  "gate_passed": true,
  "seed": 1
}
```
