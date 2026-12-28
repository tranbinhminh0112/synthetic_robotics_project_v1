# Step 1.7 — adapter smoke test

commit: c1ed6d39229f (main, dirty)
run: `20261008_105707`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| ticvla | office_seed0_ep0 | stuck | 2.48 m | 4.69 m | 3 | 2.9° | 1.290 s | 0 |
| ticvla | office_seed0_ep1 | stuck | 4.51 m | 10.17 m | 7 | 3.4° | 1.277 s | 0 |
| ticvla | office_seed0_ep2 | stuck | 5.21 m | 5.37 m | 0 | 2.7° | 1.260 s | 0 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
