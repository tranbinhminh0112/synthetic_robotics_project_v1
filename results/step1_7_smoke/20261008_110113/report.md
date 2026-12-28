# Step 1.7 — adapter smoke test

commit: c1ed6d39229f (main, dirty)
run: `20261008_110113`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| ticvla | office_seed0_ep0 | stop | 2.20 m | 4.20 m | 0 | 2.4° | 1.244 s | 0 |
| ticvla | office_seed0_ep1 | stop | 5.26 m | 10.24 m | 3 | 2.6° | 1.235 s | 0 |
| ticvla | office_seed0_ep2 | stop | 5.20 m | 7.24 m | 6 | 5.1° | 1.242 s | 0 |
| ticvla | office_seed0_ep3 | stop | 3.82 m | 5.03 m | 0 | 2.7° | 1.186 s | 0 |
| ticvla | office_seed0_ep4 | stop | 2.23 m | 4.00 m | 0 | 2.8° | 1.188 s | 0 |
| ticvla | office_seed0_ep5 | stuck | 3.26 m | 4.55 m | 7 | 5.5° | 1.214 s | 0 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
