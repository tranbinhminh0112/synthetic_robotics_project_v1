# Step 1.7 — adapter smoke test

commit: db9930f82108 (main, dirty)
run: `20261007_194716`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| streamvln | office_seed2_ep0 | stop | 1.80 m | 8.23 m | 1 | 2.8° | 0.109 s | 5 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
