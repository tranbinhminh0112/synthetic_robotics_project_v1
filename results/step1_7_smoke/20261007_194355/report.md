# Step 1.7 — adapter smoke test

commit: db9930f82108 (main, dirty)
run: `20261007_194355`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| internvla | office_seed2_ep0 | error | 8.59 m | 0.00 m | 0 | 0.0° | - | 0 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | FAIL |
| robot_moved | FAIL |
| videos_written | PASS |
| latency_recorded | FAIL |
