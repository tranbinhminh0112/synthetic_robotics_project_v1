# Step 1.7 — adapter smoke test

commit: db9930f82108 (main, dirty)
run: `20261007_194428`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| internvla | office_seed2_ep0 | max_steps | 5.56 m | 17.73 m | 6 | 6.7° | 0.524 s | 93 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
