# Step 1.7 — adapter smoke test

commit: c1ed6d39229f (main, dirty)
run: `20261008_123207`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| ticvla | office_seed0_ep0 | stuck | 1.94 m | 2.86 m | 4 | 3.1° | 2.224 s | 0 |
| ticvla | office_seed0_ep1 | stop | 4.14 m | 7.23 m | 11 | 3.4° | 2.375 s | 0 |
| ticvla | office_seed0_ep2 | stuck | 7.52 m | 1.44 m | 0 | 2.7° | 1.909 s | 0 |
| ticvla | office_seed0_ep3 | stop | 4.73 m | 8.62 m | 7 | 2.9° | 1.871 s | 0 |
| ticvla | office_seed1_ep0 | stop | 3.89 m | 3.30 m | 1 | 2.5° | 1.852 s | 0 |
| ticvla | office_seed1_ep1 | stop | 3.12 m | 4.97 m | 0 | 2.5° | 1.861 s | 0 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
