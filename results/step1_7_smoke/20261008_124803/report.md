# Step 1.7 — adapter smoke test

commit: c1ed6d39229f (main, dirty)
run: `20261008_124803`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| internvla | office_seed0_ep0 | max_steps | 8.96 m | 10.90 m | 7 | 5.8° | 1.563 s | 35 |
| internvla | office_seed0_ep1 | stop | 3.50 m | 9.93 m | 0 | 2.8° | 1.701 s | 1 |
| internvla | office_seed0_ep2 | stuck | 7.49 m | 0.90 m | 0 | 6.0° | 0.392 s | 23 |
| internvla | office_seed0_ep3 | stop | 7.37 m | 6.38 m | 2 | 5.2° | 1.141 s | 9 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
