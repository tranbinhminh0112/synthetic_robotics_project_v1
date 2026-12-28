# Step 1.1 — G1 scripted velocity replay

commit: 5f841dbcf05d (main, dirty)
run: `20261007_172054`  seed: 0
checkpoint: `model_2900.pt` from `2026-10-07_16-58-16_vln_g1_step1_1`
mjlab: `bd37751b15af`

| phase | cmd vx | mean vx | |err| vx | cmd wz | mean wz | |err| wz | max tilt | min z |
|---|---|---|---|---|---|---|---|---|
| settle | 0.00 | 0.00 | 0.017 | 0.00 | -0.00 | 0.006 | 1.5° | 0.758 |
| straight_0.5ms | 0.50 | 0.42 | 0.078 | 0.00 | 0.02 | 0.055 | 3.1° | 0.757 |
| turn_in_place | 0.00 | 0.01 | 0.010 | 0.50 | 0.07 | 0.434 | 7.1° | 0.749 |
| curve | 0.40 | 0.32 | 0.078 | 0.30 | 0.30 | 0.046 | 7.1° | 0.752 |
| stop | 0.00 | 0.01 | 0.011 | 0.00 | 0.01 | 0.008 | 3.0° | 0.756 |

| check | result |
|---|---|
| completed_full_sequence | PASS |
| no_early_termination | PASS |
| upright | PASS |
| root_height_maintained | PASS |
| tracks_linear_command | PASS |
| tracks_angular_command | FAIL |
| actually_walked | PASS |
