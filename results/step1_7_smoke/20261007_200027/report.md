# Step 1.7 — adapter smoke test

commit: db9930f82108 (main, dirty)
run: `20261007_200027`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| ticvla | office_seed2_ep0 | stuck | 4.13 m | 7.69 m | 1 | 3.1° | 1.613 s | 0 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
