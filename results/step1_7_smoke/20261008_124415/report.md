# Step 1.7 — adapter smoke test

commit: c1ed6d39229f (main, dirty)
run: `20261008_124415`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| internvla | office_seed0_ep0 | stuck | 3.74 m | 0.80 m | 0 | 6.6° | 0.543 s | 19 |
| internvla | office_seed0_ep1 | stop | 3.44 m | 9.83 m | 0 | 3.7° | 1.564 s | 6 |
| internvla | office_seed0_ep2 | stuck | 7.46 m | 0.90 m | 0 | 6.0° | 0.458 s | 22 |
| internvla | office_seed0_ep3 | stop | 7.35 m | 5.59 m | 0 | 5.5° | 1.363 s | 8 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
