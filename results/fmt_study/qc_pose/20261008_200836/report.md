# Stage 2 step 4 — generated video vs real geometry

commit: 7509c0379f91 (main, dirty)
run: `20261008_200836`  seed: 0
**12/14 clips accepted (86%)**

Trajectories are aligned with Umeyama (rotation, translation and scale) before any error is read: a monocular trajectory is only defined up to a similarity transform.

| clip | frames | conv | ATE RMSE | RPE trans | RPE rot | scale | verdict |
|---|---|---|---|---|---|---|---|
| zsNo4HB9uLZ_r000_c00 | 121 | as_given | 0.009 m | 0.007 m | 0.11° | 1.068 | accepted |
| zsNo4HB9uLZ_r000_c01 | 121 | as_given | 0.010 m | 0.007 m | 0.11° | 0.870 | accepted |
| zsNo4HB9uLZ_r000_c02 | 121 | as_given | 0.020 m | 0.010 m | 0.17° | 0.868 | accepted |
| zsNo4HB9uLZ_r000_c03 | 121 | as_given | 0.008 m | 0.005 m | 0.10° | 0.848 | accepted |
| zsNo4HB9uLZ_r000_c04 | 121 | as_given | 0.015 m | 0.005 m | 0.09° | 0.930 | accepted |
| zsNo4HB9uLZ_r000_c05 | 88 | as_given | 0.012 m | 0.005 m | 0.15° | 1.059 | accepted |
| zsNo4HB9uLZ_r001_c00 | 121 | as_given | 0.014 m | 0.008 m | 0.14° | 0.941 | accepted |
| zsNo4HB9uLZ_r001_c01 | 121 | as_given | 0.016 m | 0.007 m | 0.12° | 0.895 | accepted |
| zsNo4HB9uLZ_r002_c00 | 121 | as_given | 0.015 m | 0.007 m | 0.15° | 0.936 | accepted |
| zsNo4HB9uLZ_r002_c01 | 121 | as_given | 0.015 m | 0.008 m | 0.16° | 0.711 | scale |
| zsNo4HB9uLZ_r002_c02 | 121 | as_given | 0.005 m | 0.003 m | 0.06° | 0.692 | scale |
| zsNo4HB9uLZ_r002_c03 | 121 | as_given | 0.006 m | 0.004 m | 0.08° | 0.820 | accepted |
| zsNo4HB9uLZ_r002_c04 | 121 | as_given | 0.018 m | 0.006 m | 0.12° | 0.970 | accepted |
| zsNo4HB9uLZ_r002_c05 | 121 | as_given | 0.008 m | 0.006 m | 0.09° | 0.992 | accepted |

## Rejection accounting

| reason | clips |
|---|---|
| accepted | 12 |
| scale | 2 |

| check | result |
|---|---|
| clips_checked | PASS |
| rejection_accounting_complete | PASS |
| manifest_written | PASS |
