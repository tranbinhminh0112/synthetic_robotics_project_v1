# Step 1.7 — adapter smoke test

commit: db9930f82108 (main, dirty)
run: `20261007_200322`  seed: 0

| model | episode | end | NE | path | collisions | tilt | latency mean | arc turns |
|---|---|---|---|---|---|---|---|---|
| oracle | office_seed2_ep0 | stuck | 2.26 m | 7.95 m | 0 | 3.5° | - | 0 |
| oracle | office_seed2_ep1 | stuck | 3.09 m | 5.82 m | 0 | 3.0° | - | 0 |
| oracle | office_seed2_ep2 | stop | 0.64 m | 7.28 m | 0 | 3.3° | - | 0 |
| internvla | office_seed2_ep0 | stuck | 6.27 m | 8.65 m | 3 | 6.4° | 0.552 s | 24 |
| internvla | office_seed2_ep1 | stop | 9.10 m | 7.76 m | 0 | 4.0° | 0.313 s | 20 |
| internvla | office_seed2_ep2 | stuck | 7.10 m | 18.95 m | 0 | 3.0° | 0.577 s | 55 |
| streamvln | office_seed2_ep0 | stop | 4.69 m | 6.13 m | 1 | 3.0° | 0.090 s | 0 |
| streamvln | office_seed2_ep1 | stop | 5.41 m | 4.02 m | 1 | 3.6° | 0.090 s | 0 |
| streamvln | office_seed2_ep2 | stuck | 5.02 m | 2.62 m | 1 | 8.6° | 0.091 s | 0 |
| ticvla | office_seed2_ep0 | stuck | 4.40 m | 9.66 m | 1 | 3.3° | 1.580 s | 0 |
| ticvla | office_seed2_ep1 | stuck | 7.31 m | 1.61 m | 1 | 3.2° | 1.532 s | 0 |
| ticvla | office_seed2_ep2 | stuck | 5.84 m | 1.60 m | 1 | 2.7° | 1.546 s | 0 |

| check | result |
|---|---|
| all_models_ran | PASS |
| no_adapter_errors | PASS |
| robot_moved | PASS |
| videos_written | PASS |
| latency_recorded | PASS |
