# Step 1.1 — G1 scripted velocity replay

commit: c1ed6d39229f (main, dirty)
run: `20261007_224038`  seed: 0
checkpoint: `model_7999.pt` from `2026-10-07_21-37-33_vln_g1_spin`
mjlab: `bd37751b15af`

| phase | cmd vx | mean vx | |err| vx | cmd wz | mean wz | |err| wz | max tilt | min z |
|---|---|---|---|---|---|---|---|---|
| settle | 0.00 | -0.01 | 0.011 | 0.00 | 0.00 | 0.003 | 0.8° | 0.759 |
| spin_wz0.3 | 0.00 | 0.00 | 0.006 | 0.30 | 0.03 | 0.267 | 1.2° | 0.761 |
| rest1 | 0.00 | -0.00 | 0.004 | 0.00 | -0.03 | 0.032 | 1.2° | 0.762 |
| spin_wz0.5 | 0.00 | -0.01 | 0.016 | 0.50 | 0.18 | 0.327 | 2.8° | 0.749 |
| rest2 | 0.00 | -0.00 | 0.016 | 0.00 | -0.05 | 0.055 | 1.6° | 0.759 |
| spin_wz-0.5 | 0.00 | 0.00 | 0.004 | -0.50 | -0.05 | 0.446 | 1.6° | 0.762 |
| rest3 | 0.00 | -0.03 | 0.027 | 0.00 | 0.08 | 0.081 | 1.6° | 0.759 |
| vx0.1_wz0.5 | 0.10 | -0.00 | 0.105 | 0.50 | 0.18 | 0.336 | 1.7° | 0.739 |
| vx0.5_wz0.5 | 0.50 | 0.43 | 0.072 | 0.50 | 0.50 | 0.076 | 1.8° | 0.756 |
| straight_0.5 | 0.50 | 0.46 | 0.044 | 0.00 | 0.06 | 0.079 | 1.2° | 0.755 |
| stop | 0.00 | 0.01 | 0.013 | 0.00 | 0.01 | 0.006 | 0.8° | 0.752 |

| check | result |
|---|---|
| completed_full_sequence | PASS |
| no_early_termination | PASS |
| upright | PASS |
| root_height_maintained | PASS |
| tracks_linear_command | PASS |
| tracks_angular_command | FAIL |
| actually_walked | PASS |
