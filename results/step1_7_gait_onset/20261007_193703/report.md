# Step 1.1 — G1 scripted velocity replay

commit: db9930f82108 (main, dirty)
run: `20261007_193703`  seed: 0
checkpoint: `model_20450.pt` from `2026-10-07_16-58-16_vln_g1_step1_1`
mjlab: `bd37751b15af`

| phase | cmd vx | mean vx | |err| vx | cmd wz | mean wz | |err| wz | max tilt | min z |
|---|---|---|---|---|---|---|---|---|
| settle | 0.00 | 0.00 | 0.005 | 0.00 | 0.01 | 0.006 | 1.8° | 0.759 |
| vx0.20_turn | 0.20 | -0.00 | 0.203 | -0.40 | -0.02 | 0.375 | 4.2° | 0.758 |
| rest1 | 0.00 | 0.00 | 0.013 | 0.00 | 0.02 | 0.025 | 4.2° | 0.759 |
| vx0.30_turn | 0.30 | 0.06 | 0.244 | -0.40 | -0.16 | 0.274 | 5.4° | 0.751 |
| rest2 | 0.00 | -0.03 | 0.065 | 0.00 | 0.02 | 0.017 | 3.3° | 0.755 |
| vx0.40_turn | 0.40 | 0.28 | 0.123 | -0.40 | -0.32 | 0.131 | 3.9° | 0.754 |
| rest3 | 0.00 | -0.04 | 0.066 | 0.00 | 0.02 | 0.022 | 2.5° | 0.754 |
| vx0.50_turn | 0.50 | 0.40 | 0.098 | -0.40 | -0.32 | 0.114 | 3.1° | 0.757 |
| rest4 | 0.00 | 0.01 | 0.007 | 0.00 | -0.01 | 0.014 | 2.0° | 0.754 |
| vx0.60_turn | 0.60 | 0.51 | 0.094 | -0.40 | -0.35 | 0.101 | 3.5° | 0.757 |

| check | result |
|---|---|
| completed_full_sequence | PASS |
| no_early_termination | PASS |
| upright | PASS |
| root_height_maintained | PASS |
| tracks_linear_command | PASS |
| tracks_angular_command | PASS |
| actually_walked | PASS |
