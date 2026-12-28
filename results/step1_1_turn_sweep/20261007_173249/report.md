# Step 1.1 — G1 scripted velocity replay

commit: 5f841dbcf05d (main, dirty)
run: `20261007_173249`  seed: 0
checkpoint: `model_4200.pt` from `2026-10-07_16-58-16_vln_g1_step1_1`
mjlab: `bd37751b15af`

| phase | cmd vx | mean vx | |err| vx | cmd wz | mean wz | |err| wz | max tilt | min z |
|---|---|---|---|---|---|---|---|---|
| settle | 0.00 | 0.00 | 0.015 | 0.00 | 0.00 | 0.005 | 1.0° | 0.755 |
| vx0.0_wz0.3 | 0.00 | 0.00 | 0.005 | 0.30 | 0.01 | 0.286 | 4.7° | 0.764 |
| vx0.0_wz0.5 | 0.00 | 0.00 | 0.004 | 0.50 | 0.02 | 0.483 | 8.1° | 0.766 |
| vx0.1_wz0.5 | 0.10 | 0.01 | 0.093 | 0.50 | 0.07 | 0.430 | 8.1° | 0.762 |
| vx0.2_wz0.5 | 0.20 | 0.01 | 0.187 | 0.50 | 0.08 | 0.417 | 7.1° | 0.759 |
| vx0.3_wz0.5 | 0.30 | 0.16 | 0.140 | 0.50 | 0.46 | 0.073 | 3.6° | 0.755 |
| vx0.5_wz0.5 | 0.50 | 0.43 | 0.074 | 0.50 | 0.50 | 0.039 | 2.2° | 0.758 |
| vx0.5_wz0.0 | 0.50 | 0.43 | 0.066 | 0.00 | 0.00 | 0.059 | 1.9° | 0.756 |

| check | result |
|---|---|
| completed_full_sequence | PASS |
| no_early_termination | PASS |
| upright | PASS |
| root_height_maintained | PASS |
| tracks_linear_command | PASS |
| tracks_angular_command | PASS |
| actually_walked | PASS |
