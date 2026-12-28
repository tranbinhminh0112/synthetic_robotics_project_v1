# Stage 2 step 4 — generated video vs real geometry

commit: c1ed6d39229f (main, dirty)
run: `20261008_163422`  seed: 0
**1/1 clips accepted (100%)**

Trajectories are aligned with Umeyama (rotation, translation and scale) before any error is read: a monocular trajectory is only defined up to a similarity transform.

| clip | frames | conv | ATE RMSE | RPE trans | RPE rot | scale | verdict |
|---|---|---|---|---|---|---|---|
| office_seed0_ep1_full | 605 | as_given | 0.051 m | 0.008 m | 0.13° | 0.926 | accepted |

## Rejection accounting

| reason | clips |
|---|---|
| accepted | 1 |

| check | result |
|---|---|
| clips_checked | PASS |
| rejection_accounting_complete | PASS |
| manifest_written | PASS |
