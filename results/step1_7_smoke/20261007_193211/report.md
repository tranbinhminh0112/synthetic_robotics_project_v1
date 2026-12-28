# Step 1.7 — adapter smoke test

commit: db9930f82108 (main, dirty)
run: `20261007_193211`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| oracle | office_seed2_ep0 | stuck | 2.68 m | 7.28 m | 0 | 5.2° | - | 0 |
| oracle | office_seed2_ep1 | stuck | 5.12 m | 3.85 m | 1 | 7.6° | - | 0 |
| oracle | office_seed2_ep2 | stuck | 7.15 m | 0.09 m | 0 | 3.9° | - | 0 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | FAIL |
| videos_written | PASS |
| latency_recorded | PASS |
