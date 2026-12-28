# Step 1.7 — adapter smoke test

commit: db9930f82108 (main, dirty)
run: `20261007_194111`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| oracle | office_seed2_ep0 | stop | 0.71 m | 9.57 m | 1 | 8.5° | - | 0 |
| oracle | office_seed2_ep1 | stop | 0.78 m | 8.76 m | 0 | 8.4° | - | 0 |
| oracle | office_seed2_ep2 | stop | 0.65 m | 7.38 m | 0 | 7.9° | - | 0 |
| oracle | office_seed2_ep3 | stop | 0.73 m | 11.11 m | 0 | 7.4° | - | 0 |
| oracle | office_seed2_ep4 | stop | 0.80 m | 9.86 m | 1 | 6.6° | - | 0 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
