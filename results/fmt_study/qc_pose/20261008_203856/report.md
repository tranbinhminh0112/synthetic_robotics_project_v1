# Stage 2 step 4 — generated video vs real geometry

commit: 7509c0379f91 (main, dirty)
run: `20261008_203856`  seed: 0
**13/15 clips accepted (87%)**

Trajectories are aligned with Umeyama (rotation, translation and scale) before any error is read: a monocular trajectory is only defined up to a similarity transform.

| clip | frames | conv | ATE RMSE | RPE trans | RPE rot | scale | verdict |
|---|---|---|---|---|---|---|---|
| zsNo4HB9uLZ_r000_c00 | 121 | as_given | 0.034 m | 0.008 m | 0.11° | 1.207 | accepted |
| zsNo4HB9uLZ_r000_c01 | 121 | as_given | 0.009 m | 0.006 m | 0.10° | 0.826 | accepted |
| zsNo4HB9uLZ_r000_c02 | 121 | as_given | 0.021 m | 0.009 m | 0.15° | 0.854 | accepted |
| zsNo4HB9uLZ_r000_c03 | 121 | as_given | 0.011 m | 0.005 m | 0.09° | 0.807 | accepted |
| zsNo4HB9uLZ_r000_c04 | 121 | as_given | 0.010 m | 0.005 m | 0.09° | 0.946 | accepted |
| zsNo4HB9uLZ_r000_c05 | 87 | as_given | 0.014 m | 0.008 m | 0.18° | 0.905 | accepted |
| zsNo4HB9uLZ_r001_c00 | 121 | as_given | 0.014 m | 0.008 m | 0.14° | 0.980 | accepted |
| zsNo4HB9uLZ_r001_c01 | 121 | as_given | 0.018 m | 0.007 m | 0.12° | 0.881 | accepted |
| zsNo4HB9uLZ_r002_c00 | 121 | as_given | 0.016 m | 0.008 m | 0.15° | 0.964 | accepted |
| zsNo4HB9uLZ_r002_c01 | 121 | as_given | 0.015 m | 0.008 m | 0.16° | 0.780 | accepted |
| zsNo4HB9uLZ_r002_c02 | 121 | as_given | 0.004 m | 0.003 m | 0.06° | 0.676 | scale |
| zsNo4HB9uLZ_r002_c03 | 121 | as_given | 0.007 m | 0.005 m | 0.08° | 0.863 | accepted |
| zsNo4HB9uLZ_r002_c04 | 121 | as_given | 0.016 m | 0.006 m | 0.12° | 1.030 | accepted |
| zsNo4HB9uLZ_r002_c05 | 121 | as_given | 0.010 m | 0.007 m | 0.09° | 1.011 | accepted |
| zsNo4HB9uLZ_r002_c06 | 52 | as_given | 0.010 m | 0.009 m | 0.14° | 0.749 | scale |

## Rejection accounting

| reason | clips |
|---|---|
| accepted | 13 |
| scale | 2 |

| check | result |
|---|---|
| clips_checked | PASS |
| rejection_accounting_complete | PASS |
| manifest_written | PASS |
