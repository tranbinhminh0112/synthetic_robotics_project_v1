# Stage 1 benchmark — Unitree G1 office navigation
commit: c1ed6d39229f (main, dirty)


Episodes: frozen test manifest, 41 episodes over 6 held-out layouts.
Locomotion policy: `results/locomotion/g1_velocity_spin/2026-10-07_21-37-33_vln_g1_spin/model_5000.pt` — the same checkpoint for every row.
Brackets are 95% bootstrap confidence intervals of the mean (10000 resamples). With n = 41 they are wide on purpose: a gap smaller than the interval is not a result.

`oracle` is not a model. It is given the A* route and follows it with the same controller, so it bounds what the locomotion layer can do and any shortfall below it is navigation, not walking.

| policy | SR | SPL | NE (m) | collisions/ep | fall rate | steps | inference (s) |
|---|---|---|---|---|---|---|---|
| **oracle** | 98% <sub>[93, 100]</sub> | 0.976 <sub>[0.927, 1.000]</sub> | 0.76 <sub>[0.70, 0.85]</sub> | 1.1 <sub>[0.7, 1.5]</sub> | 0% <sub>[0, 0]</sub> | 1243 <sub>[1152, 1333]</sub> | - |
| **internvla** | 2% <sub>[0, 7]</sub> | 0.024 <sub>[0.000, 0.072]</sub> | 5.88 <sub>[5.21, 6.54]</sub> | 1.0 <sub>[0.6, 1.3]</sub> | 0% <sub>[0, 0]</sub> | 2203 <sub>[1962, 2441]</sub> | 0.932 <sub>[0.749, 1.136]</sub> |
| **streamvln** | 5% <sub>[0, 12]</sub> | 0.049 <sub>[0.000, 0.122]</sub> | 5.10 <sub>[4.39, 5.85]</sub> | 2.3 <sub>[1.7, 3.0]</sub> | 0% <sub>[0, 0]</sub> | 2135 <sub>[1905, 2363]</sub> | 0.100 <sub>[0.076, 0.129]</sub> |
| **ticvla** | 0% <sub>[0, 0]</sub> | 0.000 <sub>[0.000, 0.000]</sub> | 4.84 <sub>[4.28, 5.43]</sub> | 2.4 <sub>[1.4, 3.7]</sub> | 0% <sub>[0, 0]</sub> | 1006 <sub>[851, 1196]</sub> | 2.554 <sub>[2.297, 2.820]</sub> |

## How an episode ends

| policy | max_steps | stop | stuck |
|---|---|---|---|
| oracle | 0 | 40 | 1 |
| internvla | 16 | 19 | 6 |
| streamvln | 12 | 26 | 3 |
| ticvla | 2 | 24 | 15 |

## Metric definitions

- **SR** — the policy signalled STOP within 2.0 m of the goal. Ending a run on top of the goal without stopping is not a success: the instruction was not completed.
- **SPL** — `optimal / max(actual, optimal)` on success, 0 on failure, averaged. `optimal` is the geodesic: the any-angle shortest path on a grid inflated by the collision clearance (manifest `geodesic_length_m`). With a 2 m success radius a policy can stop short of the goal and still succeed, so SPL saturates at 1 and tracks SR closely here.
- **NE** — distance from the final position to the goal, over all episodes including failures.
- **collisions** — a PROXY: the robot's root came within 0.25 m of a wall or a piece of furniture. Entries into contact are counted, not steps spent there. True contact counting is confounded by the feet, which touch the floor every step.
- **fall rate** — fraction of episodes ending in mjlab's `fell_over` termination (base tilt past 70°).
- **inference** — mean wall-clock seconds per model call, not per control step. The models are called at different cadences (see docs/*_io.md), so this is cost per decision.

## Per-episode

| policy | episode | end | success | SPL | NE (m) | collisions | steps |
|---|---|---|---|---|---|---|---|
| oracle | office_seed2_ep0 | stop | yes | 1.000 | 0.79 | 0 | 587 |
| oracle | office_seed2_ep1 | stop | yes | 1.000 | 0.77 | 0 | 1318 |
| oracle | office_seed2_ep2 | stop | yes | 1.000 | 0.77 | 1 | 934 |
| oracle | office_seed2_ep3 | stop | yes | 1.000 | 0.78 | 0 | 600 |
| oracle | office_seed2_ep4 | stop | yes | 1.000 | 0.76 | 0 | 910 |
| oracle | office_seed2_ep5 | stop | yes | 1.000 | 0.80 | 0 | 1008 |
| oracle | office_seed2_ep6 | stop | yes | 1.000 | 0.79 | 3 | 1039 |
| oracle | office_seed3_ep0 | stop | yes | 1.000 | 0.74 | 0 | 992 |
| oracle | office_seed3_ep1 | stop | yes | 1.000 | 0.70 | 0 | 1220 |
| oracle | office_seed3_ep2 | stop | yes | 1.000 | 0.80 | 0 | 1371 |
| oracle | office_seed3_ep3 | stop | yes | 1.000 | 0.80 | 1 | 1153 |
| oracle | office_seed3_ep4 | stop | yes | 1.000 | 0.70 | 0 | 1381 |
| oracle | office_seed3_ep5 | stop | yes | 1.000 | 0.79 | 2 | 1592 |
| oracle | office_seed3_ep6 | stop | yes | 1.000 | 0.79 | 2 | 1234 |
| oracle | office_seed4_ep0 | stop | yes | 1.000 | 0.61 | 0 | 1004 |
| oracle | office_seed4_ep1 | stop | yes | 1.000 | 0.61 | 0 | 1088 |
| oracle | office_seed4_ep2 | stuck | no | 0.000 | 2.33 | 2 | 1180 |
| oracle | office_seed4_ep3 | stop | yes | 1.000 | 0.62 | 3 | 1721 |
| oracle | office_seed4_ep4 | stop | yes | 1.000 | 0.61 | 4 | 1584 |
| oracle | office_seed4_ep5 | stop | yes | 1.000 | 0.61 | 0 | 1472 |
| oracle | office_seed5_ep0 | stop | yes | 1.000 | 0.49 | 1 | 1386 |
| oracle | office_seed5_ep1 | stop | yes | 1.000 | 0.48 | 3 | 1899 |
| oracle | office_seed5_ep2 | stop | yes | 1.000 | 0.75 | 1 | 1347 |
| oracle | office_seed5_ep3 | stop | yes | 1.000 | 0.79 | 3 | 1182 |
| oracle | office_seed5_ep4 | stop | yes | 1.000 | 0.79 | 2 | 1587 |
| oracle | office_seed5_ep5 | stop | yes | 1.000 | 0.80 | 5 | 1320 |
| oracle | office_seed5_ep6 | stop | yes | 1.000 | 0.49 | 2 | 1439 |
| oracle | office_seed6_ep0 | stop | yes | 1.000 | 0.79 | 0 | 1153 |
| oracle | office_seed6_ep1 | stop | yes | 1.000 | 0.66 | 2 | 1307 |
| oracle | office_seed6_ep2 | stop | yes | 1.000 | 0.74 | 0 | 786 |
| oracle | office_seed6_ep3 | stop | yes | 1.000 | 0.72 | 1 | 1389 |
| oracle | office_seed6_ep4 | stop | yes | 1.000 | 0.60 | 0 | 1075 |
| oracle | office_seed6_ep5 | stop | yes | 1.000 | 0.66 | 3 | 1285 |
| oracle | office_seed6_ep6 | stop | yes | 1.000 | 0.80 | 2 | 1372 |
| oracle | office_seed7_ep0 | stop | yes | 1.000 | 0.80 | 0 | 1586 |
| oracle | office_seed7_ep1 | stop | yes | 1.000 | 0.79 | 0 | 954 |
| oracle | office_seed7_ep2 | stop | yes | 1.000 | 0.79 | 0 | 756 |
| oracle | office_seed7_ep3 | stop | yes | 1.000 | 0.75 | 0 | 1390 |
| oracle | office_seed7_ep4 | stop | yes | 1.000 | 0.72 | 0 | 1515 |
| oracle | office_seed7_ep5 | stop | yes | 1.000 | 0.80 | 1 | 1677 |
| oracle | office_seed7_ep6 | stop | yes | 1.000 | 0.70 | 0 | 1158 |
| internvla | office_seed2_ep0 | stuck | no | 0.000 | 4.13 | 3 | 1400 |
| internvla | office_seed2_ep1 | max_steps | no | 0.000 | 6.55 | 0 | 3000 |
| internvla | office_seed2_ep2 | stop | no | 0.000 | 4.72 | 0 | 1096 |
| internvla | office_seed2_ep3 | max_steps | no | 0.000 | 3.11 | 2 | 3000 |
| internvla | office_seed2_ep4 | max_steps | no | 0.000 | 5.31 | 2 | 3000 |
| internvla | office_seed2_ep5 | stop | no | 0.000 | 6.30 | 1 | 1478 |
| internvla | office_seed2_ep6 | stop | no | 0.000 | 7.20 | 0 | 1132 |
| internvla | office_seed3_ep0 | stop | no | 0.000 | 5.52 | 0 | 1457 |
| internvla | office_seed3_ep1 | stop | no | 0.000 | 8.01 | 0 | 947 |
| internvla | office_seed3_ep2 | max_steps | no | 0.000 | 7.89 | 0 | 3000 |
| internvla | office_seed3_ep3 | stuck | no | 0.000 | 6.65 | 2 | 2100 |
| internvla | office_seed3_ep4 | stop | no | 0.000 | 5.01 | 3 | 1336 |
| internvla | office_seed3_ep5 | stuck | no | 0.000 | 6.68 | 1 | 2650 |
| internvla | office_seed3_ep6 | stop | no | 0.000 | 11.66 | 0 | 1971 |
| internvla | office_seed4_ep0 | stop | no | 0.000 | 5.10 | 2 | 1301 |
| internvla | office_seed4_ep1 | max_steps | no | 0.000 | 7.19 | 0 | 3000 |
| internvla | office_seed4_ep2 | stop | no | 0.000 | 2.19 | 1 | 2840 |
| internvla | office_seed4_ep3 | stop | no | 0.000 | 5.25 | 4 | 1656 |
| internvla | office_seed4_ep4 | max_steps | no | 0.000 | 6.64 | 1 | 3000 |
| internvla | office_seed4_ep5 | stuck | no | 0.000 | 6.98 | 0 | 1760 |
| internvla | office_seed5_ep0 | stop | no | 0.000 | 4.25 | 0 | 1719 |
| internvla | office_seed5_ep1 | max_steps | no | 0.000 | 6.68 | 0 | 3000 |
| internvla | office_seed5_ep2 | max_steps | no | 0.000 | 5.85 | 1 | 3000 |
| internvla | office_seed5_ep3 | stop | yes | 0.985 | 1.24 | 0 | 2878 |
| internvla | office_seed5_ep4 | max_steps | no | 0.000 | 6.64 | 0 | 3000 |
| internvla | office_seed5_ep5 | stuck | no | 0.000 | 5.84 | 1 | 2560 |
| internvla | office_seed5_ep6 | max_steps | no | 0.000 | 2.05 | 3 | 3000 |
| internvla | office_seed6_ep0 | max_steps | no | 0.000 | 6.54 | 0 | 3000 |
| internvla | office_seed6_ep1 | stop | no | 0.000 | 6.65 | 0 | 1558 |
| internvla | office_seed6_ep2 | max_steps | no | 0.000 | 4.96 | 0 | 3000 |
| internvla | office_seed6_ep3 | stuck | no | 0.000 | 4.63 | 0 | 1238 |
| internvla | office_seed6_ep4 | stop | no | 0.000 | 2.03 | 1 | 951 |
| internvla | office_seed6_ep5 | max_steps | no | 0.000 | 5.44 | 0 | 3000 |
| internvla | office_seed6_ep6 | max_steps | no | 0.000 | 8.37 | 4 | 3000 |
| internvla | office_seed7_ep0 | stop | no | 0.000 | 4.92 | 1 | 1251 |
| internvla | office_seed7_ep1 | stop | no | 0.000 | 3.57 | 2 | 1849 |
| internvla | office_seed7_ep2 | stop | no | 0.000 | 8.16 | 1 | 1378 |
| internvla | office_seed7_ep3 | stop | no | 0.000 | 9.25 | 1 | 2465 |
| internvla | office_seed7_ep4 | stop | no | 0.000 | 3.87 | 2 | 1351 |
| internvla | office_seed7_ep5 | max_steps | no | 0.000 | 10.26 | 0 | 3000 |
| internvla | office_seed7_ep6 | max_steps | no | 0.000 | 7.63 | 1 | 3000 |
| streamvln | office_seed2_ep0 | stop | no | 0.000 | 4.50 | 2 | 1152 |
| streamvln | office_seed2_ep1 | stop | no | 0.000 | 7.12 | 2 | 2012 |
| streamvln | office_seed2_ep2 | stop | no | 0.000 | 5.68 | 1 | 2410 |
| streamvln | office_seed2_ep3 | stop | no | 0.000 | 2.43 | 8 | 2857 |
| streamvln | office_seed2_ep4 | stop | no | 0.000 | 2.25 | 2 | 961 |
| streamvln | office_seed2_ep5 | stop | no | 0.000 | 10.26 | 1 | 1407 |
| streamvln | office_seed2_ep6 | stop | yes | 1.000 | 1.66 | 3 | 2061 |
| streamvln | office_seed3_ep0 | stop | no | 0.000 | 5.94 | 0 | 1317 |
| streamvln | office_seed3_ep1 | stop | no | 0.000 | 8.91 | 3 | 2635 |
| streamvln | office_seed3_ep2 | max_steps | no | 0.000 | 3.66 | 2 | 3000 |
| streamvln | office_seed3_ep3 | stop | no | 0.000 | 6.53 | 4 | 1738 |
| streamvln | office_seed3_ep4 | stop | no | 0.000 | 5.52 | 2 | 934 |
| streamvln | office_seed3_ep5 | stop | no | 0.000 | 3.14 | 1 | 1260 |
| streamvln | office_seed3_ep6 | stop | no | 0.000 | 12.07 | 0 | 2935 |
| streamvln | office_seed4_ep0 | stop | no | 0.000 | 5.01 | 1 | 1599 |
| streamvln | office_seed4_ep1 | stop | no | 0.000 | 5.14 | 7 | 1866 |
| streamvln | office_seed4_ep2 | max_steps | no | 0.000 | 8.29 | 3 | 3000 |
| streamvln | office_seed4_ep3 | max_steps | no | 0.000 | 2.37 | 2 | 3000 |
| streamvln | office_seed4_ep4 | max_steps | no | 0.000 | 6.62 | 7 | 3000 |
| streamvln | office_seed4_ep5 | max_steps | no | 0.000 | 5.72 | 8 | 3000 |
| streamvln | office_seed5_ep0 | stop | no | 0.000 | 2.15 | 2 | 1260 |
| streamvln | office_seed5_ep1 | stop | no | 0.000 | 4.49 | 1 | 1941 |
| streamvln | office_seed5_ep2 | stuck | no | 0.000 | 6.22 | 2 | 1010 |
| streamvln | office_seed5_ep3 | stop | no | 0.000 | 4.83 | 6 | 2326 |
| streamvln | office_seed5_ep4 | max_steps | no | 0.000 | 5.73 | 3 | 3000 |
| streamvln | office_seed5_ep5 | stuck | no | 0.000 | 5.58 | 2 | 2700 |
| streamvln | office_seed5_ep6 | max_steps | no | 0.000 | 4.75 | 2 | 3000 |
| streamvln | office_seed6_ep0 | max_steps | no | 0.000 | 5.26 | 1 | 3000 |
| streamvln | office_seed6_ep1 | stop | no | 0.000 | 5.25 | 0 | 2246 |
| streamvln | office_seed6_ep2 | stop | yes | 1.000 | 1.73 | 1 | 1159 |
| streamvln | office_seed6_ep3 | stop | no | 0.000 | 2.76 | 0 | 1247 |
| streamvln | office_seed6_ep4 | stop | no | 0.000 | 3.75 | 1 | 1336 |
| streamvln | office_seed6_ep5 | max_steps | no | 0.000 | 5.59 | 1 | 3000 |
| streamvln | office_seed6_ep6 | max_steps | no | 0.000 | 6.97 | 4 | 3000 |
| streamvln | office_seed7_ep0 | stop | no | 0.000 | 2.69 | 1 | 1883 |
| streamvln | office_seed7_ep1 | max_steps | no | 0.000 | 1.96 | 1 | 3000 |
| streamvln | office_seed7_ep2 | stop | no | 0.000 | 6.27 | 1 | 1793 |
| streamvln | office_seed7_ep3 | max_steps | no | 0.000 | 7.64 | 4 | 3000 |
| streamvln | office_seed7_ep4 | stuck | no | 0.000 | 2.42 | 0 | 1990 |
| streamvln | office_seed7_ep5 | stop | no | 0.000 | 2.76 | 2 | 1805 |
| streamvln | office_seed7_ep6 | stop | no | 0.000 | 7.47 | 0 | 1683 |
| ticvla | office_seed2_ep0 | stop | no | 0.000 | 3.39 | 8 | 1051 |
| ticvla | office_seed2_ep1 | stuck | no | 0.000 | 7.20 | 2 | 1330 |
| ticvla | office_seed2_ep2 | stop | no | 0.000 | 4.57 | 0 | 601 |
| ticvla | office_seed2_ep3 | stop | no | 0.000 | 3.31 | 0 | 401 |
| ticvla | office_seed2_ep4 | stop | no | 0.000 | 3.93 | 0 | 651 |
| ticvla | office_seed2_ep5 | stop | no | 0.000 | 4.38 | 0 | 551 |
| ticvla | office_seed2_ep6 | stop | no | 0.000 | 5.53 | 0 | 751 |
| ticvla | office_seed3_ep0 | stop | no | 0.000 | 3.90 | 5 | 801 |
| ticvla | office_seed3_ep1 | stop | no | 0.000 | 6.95 | 0 | 851 |
| ticvla | office_seed3_ep2 | stop | no | 0.000 | 7.40 | 0 | 751 |
| ticvla | office_seed3_ep3 | stop | no | 0.000 | 2.98 | 2 | 651 |
| ticvla | office_seed3_ep4 | stop | no | 0.000 | 4.23 | 2 | 951 |
| ticvla | office_seed3_ep5 | stop | no | 0.000 | 2.87 | 0 | 951 |
| ticvla | office_seed3_ep6 | stuck | no | 0.000 | 6.62 | 1 | 950 |
| ticvla | office_seed4_ep0 | stop | no | 0.000 | 2.17 | 6 | 901 |
| ticvla | office_seed4_ep1 | stop | no | 0.000 | 3.63 | 6 | 951 |
| ticvla | office_seed4_ep2 | stop | no | 0.000 | 3.53 | 0 | 501 |
| ticvla | office_seed4_ep3 | stop | no | 0.000 | 3.01 | 0 | 851 |
| ticvla | office_seed4_ep4 | stuck | no | 0.000 | 6.64 | 5 | 1210 |
| ticvla | office_seed4_ep5 | stuck | no | 0.000 | 6.69 | 0 | 730 |
| ticvla | office_seed5_ep0 | stop | no | 0.000 | 3.43 | 0 | 601 |
| ticvla | office_seed5_ep1 | stop | no | 0.000 | 4.57 | 8 | 901 |
| ticvla | office_seed5_ep2 | stuck | no | 0.000 | 8.21 | 1 | 1276 |
| ticvla | office_seed5_ep3 | stuck | no | 0.000 | 5.57 | 1 | 650 |
| ticvla | office_seed5_ep4 | stuck | no | 0.000 | 5.03 | 1 | 1000 |
| ticvla | office_seed5_ep5 | stuck | no | 0.000 | 4.58 | 1 | 820 |
| ticvla | office_seed5_ep6 | stuck | no | 0.000 | 8.15 | 0 | 610 |
| ticvla | office_seed6_ep0 | stuck | no | 0.000 | 6.18 | 0 | 401 |
| ticvla | office_seed6_ep1 | stop | no | 0.000 | 4.01 | 5 | 901 |
| ticvla | office_seed6_ep2 | stuck | no | 0.000 | 4.47 | 0 | 1000 |
| ticvla | office_seed6_ep3 | stop | no | 0.000 | 3.67 | 0 | 1001 |
| ticvla | office_seed6_ep4 | stop | no | 0.000 | 3.31 | 0 | 851 |
| ticvla | office_seed6_ep5 | stuck | no | 0.000 | 4.12 | 9 | 1320 |
| ticvla | office_seed6_ep6 | stuck | no | 0.000 | 6.87 | 3 | 2492 |
| ticvla | office_seed7_ep0 | stop | no | 0.000 | 2.82 | 2 | 1001 |
| ticvla | office_seed7_ep1 | stop | no | 0.000 | 2.21 | 0 | 851 |
| ticvla | office_seed7_ep2 | max_steps | no | 0.000 | 6.65 | 20 | 3000 |
| ticvla | office_seed7_ep3 | stuck | no | 0.000 | 8.19 | 3 | 1020 |
| ticvla | office_seed7_ep4 | stop | no | 0.000 | 2.59 | 2 | 1151 |
| ticvla | office_seed7_ep5 | max_steps | no | 0.000 | 2.18 | 5 | 3000 |
| ticvla | office_seed7_ep6 | stuck | no | 0.000 | 8.66 | 2 | 1030 |
