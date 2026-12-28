# Step 1.7 — adapter smoke test

commit: c1ed6d39229f (main, dirty)
run: `20261008_125318`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| internvla | office_seed0_ep0 | max_steps | 7.22 m | 10.07 m | 2 | 6.8° | 0.727 s | 31 |
| internvla | office_seed0_ep1 | stop | 3.50 m | 10.05 m | 1 | 3.6° | 0.772 s | 2 |
| internvla | office_seed0_ep2 | stuck | 7.45 m | 1.04 m | 0 | 2.7° | 0.159 s | 22 |
| internvla | office_seed0_ep3 | stuck | 6.74 m | 6.27 m | 0 | 3.5° | 0.588 s | 15 |
| streamvln | office_seed0_ep0 | stop | 10.21 m | 7.28 m | 0 | 3.1° | 0.061 s | 16 |
| streamvln | office_seed0_ep1 | stop | 2.62 m | 9.57 m | 0 | 3.1° | 0.049 s | 7 |
| streamvln | office_seed0_ep2 | fell | 7.47 m | 8.60 m | 5 | 69.4° | 0.050 s | 31 |
| streamvln | office_seed0_ep3 | stop | 3.93 m | 12.06 m | 5 | 4.3° | 0.051 s | 16 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
