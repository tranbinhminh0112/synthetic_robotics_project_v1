# Step 1.1 — G1 scripted velocity replay

commit: 068728484c09 (main, dirty)
run: `20261007_170357`  seed: 0
checkpoint: `model_500.pt` from `2026-10-07_16-58-16_vln_g1_step1_1`
mjlab: `bd37751b15af`

| phase | cmd vx | mean vx | |err| vx | cmd wz | mean wz | |err| wz | max tilt | min z |
|---|---|---|---|---|---|---|---|---|
| settle | 0.00 | -0.01 | 0.039 | 0.00 | 0.01 | 0.048 | 1.1° | 0.751 |
| straight_0.5ms | 0.50 | -0.00 | 0.501 | 0.00 | 0.00 | 0.009 | 1.4° | 0.749 |
| turn_in_place | 0.00 | 0.00 | 0.004 | 0.50 | 0.01 | 0.494 | 1.4° | 0.752 |
| curve | 0.40 | -0.00 | 0.400 | 0.30 | 0.00 | 0.297 | 1.7° | 0.752 |
| stop | 0.00 | 0.00 | 0.011 | 0.00 | -0.00 | 0.009 | 1.6° | 0.752 |

| check | result |
|---|---|
| completed_full_sequence | PASS |
| no_early_termination | PASS |
| upright | PASS |
| root_height_maintained | PASS |
| tracks_linear_command | FAIL |
| tracks_angular_command | FAIL |
| actually_walked | FAIL |
