# Step 1.7 — adapter smoke test

commit: db9930f82108 (main, dirty)
run: `20261007_192958`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| oracle | office_seed2_ep0 | stuck | 5.05 m | 4.12 m | 0 | 4.8° | - | 0 |
| oracle | office_seed2_ep1 | stuck | 5.27 m | 3.46 m | 0 | 1.8° | - | 0 |
| oracle | office_seed2_ep2 | stuck | 6.16 m | 1.45 m | 0 | 5.6° | - | 0 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
