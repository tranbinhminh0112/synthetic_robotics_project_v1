# Step 1.7 — adapter smoke test

commit: c1ed6d39229f (main, dirty)
run: `20261008_125653`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| internvla | office_seed0_ep0 | max_steps | 6.66 m | 6.47 m | 1 | 6.3° | 0.663 s | 33 |
| internvla | office_seed0_ep1 | stop | 3.55 m | 9.78 m | 2 | 3.0° | 0.788 s | 1 |
| internvla | office_seed0_ep2 | max_steps | 7.45 m | 2.76 m | 1 | 4.9° | 0.228 s | 55 |
| internvla | office_seed0_ep3 | stop | 2.50 m | 10.93 m | 0 | 2.8° | 0.829 s | 0 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
