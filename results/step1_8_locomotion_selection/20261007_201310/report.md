# Locomotion checkpoint selection (train split only)

commit: a01ef1e2cbed (main, dirty)
6 train episodes, max 2000 steps, oracle adapter.

| iteration | SR | SPL | NE (m) | collisions | fall rate |
|---|---|---|---|---|---|
| 2500 | 100% | 1.000 | 0.68 | 1.2 | 0% |
| 5000 | 100% | 1.000 | 0.67 | 1.5 | 0% |
| 7500 | 100% | 1.000 | 0.67 | 1.7 | 0% |
| 10000 **<- chosen** | 100% | 1.000 | 0.67 | 1.7 | 0% |
| 12500 | 100% | 1.000 | 0.70 | 0.3 | 0% |
| 15000 | 83% | 0.833 | 1.20 | 0.3 | 0% |
| 17500 | 67% | 0.667 | 1.37 | 0.8 | 0% |
| 20000 | 17% | 0.167 | 2.42 | 0.7 | 0% |
| 22500 | 33% | 0.333 | 2.24 | 0.5 | 0% |
| 23450 | 100% | 1.000 | 0.68 | 1.0 | 0% |

Chosen: `/home/ubuntu/github/robotics project/results/locomotion/g1_velocity/2026-10-07_16-58-16_vln_g1_step1_1/model_10000.pt`

Selected on the TRAIN layouts. The test manifest was not touched.
