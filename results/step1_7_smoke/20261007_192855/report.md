# Step 1.7 — adapter smoke test

commit: db9930f82108 (main, dirty)
run: `20261007_192855`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| oracle | office_seed2_ep0 | stuck | 10.64 m | 0.18 m | 1 | 17.6° | - | 0 |
| oracle | office_seed2_ep1 | stuck | 6.19 m | 3.74 m | 2 | 3.2° | - | 0 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | FAIL |
| videos_written | PASS |
| latency_recorded | PASS |
