# Locomotion checkpoint selection (train split only)

commit: c1ed6d39229f (main, dirty)
6 train episodes, max 3000 steps, oracle adapter.

| iteration | SR | SPL | NE (m) | collisions | fall rate |
|---|---|---|---|---|---|
| 1000 | 0% | 0.000 | 2.65 | 0.0 | 0% |
| 2000 | 0% | 0.000 | 2.38 | 0.0 | 0% |
| 3000 | 83% | 0.833 | 0.94 | 0.5 | 0% |
| 4000 | 67% | 0.667 | 0.86 | 1.8 | 0% |
| 5000 **<- chosen** | 100% | 1.000 | 0.68 | 0.7 | 0% |
| 6000 | 33% | 0.333 | 1.52 | 2.0 | 0% |
| 7000 | 50% | 0.500 | 1.58 | 0.0 | 0% |
| 7999 | 17% | 0.167 | 1.83 | 1.2 | 0% |

Chosen: `/home/ubuntu/github/robotics project/results/locomotion/g1_velocity_spin/2026-10-07_21-37-33_vln_g1_spin/model_5000.pt`

Selected on the TRAIN layouts. The test manifest was not touched.
