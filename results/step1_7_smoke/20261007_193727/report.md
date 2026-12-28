# Step 1.7 — adapter smoke test

commit: db9930f82108 (main, dirty)
run: `20261007_193727`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| oracle | office_seed2_ep0 | stuck | 2.63 m | 7.16 m | 1 | 3.2° | - | 0 |
| oracle | office_seed2_ep1 | stuck | 5.33 m | 3.29 m | 1 | 4.2° | - | 0 |
| oracle | office_seed2_ep2 | stop | 0.64 m | 7.09 m | 2 | 2.3° | - | 0 |
| oracle | office_seed2_ep3 | stuck | 2.39 m | 8.83 m | 2 | 3.9° | - | 0 |
| oracle | office_seed2_ep4 | stuck | 2.95 m | 4.74 m | 2 | 4.4° | - | 0 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
