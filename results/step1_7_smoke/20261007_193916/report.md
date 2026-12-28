# Step 1.7 — adapter smoke test

commit: db9930f82108 (main, dirty)
run: `20261007_193916`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| oracle | office_seed2_ep0 | stuck | 2.66 m | 7.25 m | 1 | 4.8° | - | 0 |
| oracle | office_seed2_ep1 | stuck | 3.09 m | 5.88 m | 3 | 6.7° | - | 0 |
| oracle | office_seed2_ep2 | stop | 0.64 m | 7.19 m | 0 | 3.8° | - | 0 |
| oracle | office_seed2_ep3 | stuck | 2.37 m | 9.01 m | 1 | 3.4° | - | 0 |
| oracle | office_seed2_ep4 | stuck | 3.01 m | 4.74 m | 1 | 6.7° | - | 0 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
