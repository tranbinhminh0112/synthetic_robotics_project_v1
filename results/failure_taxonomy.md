# Stage 1 — failure taxonomy

Five labels are decided from the logs. Two cannot be: whether the model misunderstood the instruction, and whether it misread what it saw. Those are left blank in `results/failure_labels.csv` for a person to fill in after watching the videos.

| policy | high_collision | off_route | reached_not_stopped | stuck | success | timeout | wrong_stop |
|---|---|---|---|---|---|---|---|
| oracle | 0 | 0 | 0 | 1 | 40 | 0 | 0 |
| internvla | 3 | 4 | 1 | 6 | 1 | 14 | 12 |
| streamvln | 11 | 7 | 1 | 3 | 2 | 5 | 12 |
| ticvla | 8 | 0 | 0 | 15 | 0 | 0 | 18 |

## How the automatic labels are decided

First match wins, physical causes first, because a fall is what ended the episode even if the robot was also off route.

| label | rule |
|---|---|
| `fell` | mjlab's `fell_over` termination fired (base past 70°) |
| `reached_not_stopped` | was within 2.0 m of the goal at some point but never called STOP there |
| `stuck` | moved under 0.3 m in 400 control steps |
| `high_collision` | at least 3 proximity-contact events |
| `off_route` | came more than 2.5 m from the A* route at some point |
| `wrong_stop` | signalled STOP further than 2.0 m from the goal with none of the above |
| `timeout` | ran out of steps with none of the above |

## To fill in by hand

| column | meaning |
|---|---|
| `instruction_not_followed` | the robot moved competently but to the wrong place: it did not do what the sentence asked |
| `perception_error` | the robot acted on something it saw wrongly — a wall taken for a doorway, the named object not recognised |
| `notes` | anything the two columns above do not capture |

These two are not independent of the automatic label. An episode can be `off_route` *because* the instruction was misread; the automatic label says what happened, the manual columns say why.

## Failures to review

| policy | episode | automatic | NE (m) | deviation (m) | video |
|---|---|---|---|---|---|
| oracle | office_seed4_ep2 | stuck | 2.33 | 0.194 | office_seed4_ep2.mp4 |
| internvla | office_seed2_ep0 | stuck | 4.125 | 1.971 | office_seed2_ep0.mp4 |
| internvla | office_seed2_ep1 | timeout | 6.554 | 0.336 | office_seed2_ep1.mp4 |
| internvla | office_seed2_ep2 | wrong_stop | 4.724 | 0.239 | office_seed2_ep2.mp4 |
| internvla | office_seed2_ep3 | timeout | 3.114 | 1.872 | office_seed2_ep3.mp4 |
| internvla | office_seed2_ep4 | timeout | 5.312 | 1.159 | office_seed2_ep4.mp4 |
| internvla | office_seed2_ep5 | off_route | 6.302 | 2.635 | office_seed2_ep5.mp4 |
| internvla | office_seed2_ep6 | wrong_stop | 7.202 | 0.121 | office_seed2_ep6.mp4 |
| internvla | office_seed3_ep0 | wrong_stop | 5.524 | 0.268 | office_seed3_ep0.mp4 |
| internvla | office_seed3_ep1 | wrong_stop | 8.012 | 0.098 | office_seed3_ep1.mp4 |
| internvla | office_seed3_ep2 | timeout | 7.888 | 0.271 | office_seed3_ep2.mp4 |
| internvla | office_seed3_ep3 | stuck | 6.647 | 2.731 | office_seed3_ep3.mp4 |
| internvla | office_seed3_ep4 | high_collision | 5.014 | 2.84 | office_seed3_ep4.mp4 |
| internvla | office_seed3_ep5 | stuck | 6.679 | 1.429 | office_seed3_ep5.mp4 |
| internvla | office_seed3_ep6 | off_route | 11.658 | 5.539 | office_seed3_ep6.mp4 |
| internvla | office_seed4_ep0 | off_route | 5.105 | 3.619 | office_seed4_ep0.mp4 |
| internvla | office_seed4_ep1 | timeout | 7.191 | 0.223 | office_seed4_ep1.mp4 |
| internvla | office_seed4_ep2 | wrong_stop | 2.186 | 1.012 | office_seed4_ep2.mp4 |
| internvla | office_seed4_ep3 | high_collision | 5.248 | 2.188 | office_seed4_ep3.mp4 |
| internvla | office_seed4_ep4 | timeout | 6.637 | 0.229 | office_seed4_ep4.mp4 |
| internvla | office_seed4_ep5 | stuck | 6.982 | 0.216 | office_seed4_ep5.mp4 |
| internvla | office_seed5_ep0 | wrong_stop | 4.252 | 0.144 | office_seed5_ep0.mp4 |
| internvla | office_seed5_ep1 | timeout | 6.676 | 2.011 | office_seed5_ep1.mp4 |
| internvla | office_seed5_ep2 | timeout | 5.85 | 0.282 | office_seed5_ep2.mp4 |
| internvla | office_seed5_ep4 | timeout | 6.643 | 0.217 | office_seed5_ep4.mp4 |
| internvla | office_seed5_ep5 | stuck | 5.841 | 0.351 | office_seed5_ep5.mp4 |
| internvla | office_seed5_ep6 | reached_not_stopped | 2.05 | 0.405 | office_seed5_ep6.mp4 |
| internvla | office_seed6_ep0 | timeout | 6.536 | 0.308 | office_seed6_ep0.mp4 |
| internvla | office_seed6_ep1 | wrong_stop | 6.647 | 0.237 | office_seed6_ep1.mp4 |
| internvla | office_seed6_ep2 | timeout | 4.959 | 0.62 | office_seed6_ep2.mp4 |
| internvla | office_seed6_ep3 | stuck | 4.632 | 1.301 | office_seed6_ep3.mp4 |
| internvla | office_seed6_ep4 | wrong_stop | 2.027 | 0.456 | office_seed6_ep4.mp4 |
| internvla | office_seed6_ep5 | timeout | 5.442 | 1.428 | office_seed6_ep5.mp4 |
| internvla | office_seed6_ep6 | high_collision | 8.368 | 5.245 | office_seed6_ep6.mp4 |
| internvla | office_seed7_ep0 | wrong_stop | 4.924 | 1.832 | office_seed7_ep0.mp4 |
| internvla | office_seed7_ep1 | wrong_stop | 3.575 | 1.873 | office_seed7_ep1.mp4 |
| internvla | office_seed7_ep2 | off_route | 8.162 | 7.399 | office_seed7_ep2.mp4 |
| internvla | office_seed7_ep3 | wrong_stop | 9.247 | 1.929 | office_seed7_ep3.mp4 |
| internvla | office_seed7_ep4 | wrong_stop | 3.869 | 1.863 | office_seed7_ep4.mp4 |
| internvla | office_seed7_ep5 | timeout | 10.264 | 0.359 | office_seed7_ep5.mp4 |
| internvla | office_seed7_ep6 | timeout | 7.631 | 0.327 | office_seed7_ep6.mp4 |
| streamvln | office_seed2_ep0 | wrong_stop | 4.498 | 2.413 | office_seed2_ep0.mp4 |
| streamvln | office_seed2_ep1 | wrong_stop | 7.116 | 1.098 | office_seed2_ep1.mp4 |
| streamvln | office_seed2_ep2 | off_route | 5.681 | 3.827 | office_seed2_ep2.mp4 |
| streamvln | office_seed2_ep3 | high_collision | 2.426 | 1.811 | office_seed2_ep3.mp4 |
| streamvln | office_seed2_ep4 | wrong_stop | 2.245 | 0.652 | office_seed2_ep4.mp4 |
| streamvln | office_seed2_ep5 | off_route | 10.263 | 4.732 | office_seed2_ep5.mp4 |
| streamvln | office_seed3_ep0 | off_route | 5.942 | 4.521 | office_seed3_ep0.mp4 |
| streamvln | office_seed3_ep1 | high_collision | 8.906 | 4.697 | office_seed3_ep1.mp4 |
| streamvln | office_seed3_ep2 | timeout | 3.655 | 1.955 | office_seed3_ep2.mp4 |
| streamvln | office_seed3_ep3 | high_collision | 6.526 | 3.351 | office_seed3_ep3.mp4 |
| streamvln | office_seed3_ep4 | wrong_stop | 5.523 | 1.968 | office_seed3_ep4.mp4 |
| streamvln | office_seed3_ep5 | wrong_stop | 3.142 | 0.564 | office_seed3_ep5.mp4 |
| streamvln | office_seed3_ep6 | off_route | 12.068 | 6.181 | office_seed3_ep6.mp4 |
| streamvln | office_seed4_ep0 | off_route | 5.013 | 3.646 | office_seed4_ep0.mp4 |
| streamvln | office_seed4_ep1 | high_collision | 5.14 | 3.922 | office_seed4_ep1.mp4 |
| streamvln | office_seed4_ep2 | high_collision | 8.289 | 3.551 | office_seed4_ep2.mp4 |
| streamvln | office_seed4_ep3 | timeout | 2.371 | 1.854 | office_seed4_ep3.mp4 |
| streamvln | office_seed4_ep4 | high_collision | 6.619 | 0.61 | office_seed4_ep4.mp4 |
| streamvln | office_seed4_ep5 | high_collision | 5.716 | 0.524 | office_seed4_ep5.mp4 |
| streamvln | office_seed5_ep0 | wrong_stop | 2.146 | 0.86 | office_seed5_ep0.mp4 |
| streamvln | office_seed5_ep1 | wrong_stop | 4.488 | 1.845 | office_seed5_ep1.mp4 |
| streamvln | office_seed5_ep2 | stuck | 6.216 | 0.475 | office_seed5_ep2.mp4 |
| streamvln | office_seed5_ep3 | high_collision | 4.834 | 2.78 | office_seed5_ep3.mp4 |
| streamvln | office_seed5_ep4 | high_collision | 5.734 | 0.36 | office_seed5_ep4.mp4 |
| streamvln | office_seed5_ep5 | stuck | 5.577 | 0.532 | office_seed5_ep5.mp4 |
| streamvln | office_seed5_ep6 | timeout | 4.75 | 0.575 | office_seed5_ep6.mp4 |
| streamvln | office_seed6_ep0 | timeout | 5.258 | 0.401 | office_seed6_ep0.mp4 |
| streamvln | office_seed6_ep1 | off_route | 5.248 | 3.409 | office_seed6_ep1.mp4 |
| streamvln | office_seed6_ep3 | wrong_stop | 2.757 | 0.205 | office_seed6_ep3.mp4 |
| streamvln | office_seed6_ep4 | wrong_stop | 3.751 | 1.836 | office_seed6_ep4.mp4 |
| streamvln | office_seed6_ep5 | timeout | 5.588 | 1.723 | office_seed6_ep5.mp4 |
| streamvln | office_seed6_ep6 | high_collision | 6.971 | 0.806 | office_seed6_ep6.mp4 |
| streamvln | office_seed7_ep0 | wrong_stop | 2.688 | 0.389 | office_seed7_ep0.mp4 |
| streamvln | office_seed7_ep1 | reached_not_stopped | 1.962 | 0.711 | office_seed7_ep1.mp4 |
| streamvln | office_seed7_ep2 | off_route | 6.273 | 5.845 | office_seed7_ep2.mp4 |
| streamvln | office_seed7_ep3 | high_collision | 7.64 | 1.086 | office_seed7_ep3.mp4 |
| streamvln | office_seed7_ep4 | stuck | 2.424 | 0.448 | office_seed7_ep4.mp4 |
| streamvln | office_seed7_ep5 | wrong_stop | 2.76 | 0.28 | office_seed7_ep5.mp4 |
| streamvln | office_seed7_ep6 | wrong_stop | 7.471 | 1.465 | office_seed7_ep6.mp4 |
| ticvla | office_seed2_ep0 | high_collision | 3.393 | 2.673 | office_seed2_ep0.mp4 |
| ticvla | office_seed2_ep1 | stuck | 7.199 | 1.123 | office_seed2_ep1.mp4 |
| ticvla | office_seed2_ep2 | wrong_stop | 4.567 | 2.36 | office_seed2_ep2.mp4 |
| ticvla | office_seed2_ep3 | wrong_stop | 3.312 | 0.695 | office_seed2_ep3.mp4 |
| ticvla | office_seed2_ep4 | wrong_stop | 3.927 | 1.348 | office_seed2_ep4.mp4 |
| ticvla | office_seed2_ep5 | wrong_stop | 4.384 | 1.339 | office_seed2_ep5.mp4 |
| ticvla | office_seed2_ep6 | wrong_stop | 5.527 | 0.893 | office_seed2_ep6.mp4 |
| ticvla | office_seed3_ep0 | high_collision | 3.903 | 1.477 | office_seed3_ep0.mp4 |
| ticvla | office_seed3_ep1 | wrong_stop | 6.95 | 0.162 | office_seed3_ep1.mp4 |
| ticvla | office_seed3_ep2 | wrong_stop | 7.404 | 1.093 | office_seed3_ep2.mp4 |
| ticvla | office_seed3_ep3 | wrong_stop | 2.982 | 0.215 | office_seed3_ep3.mp4 |
| ticvla | office_seed3_ep4 | wrong_stop | 4.229 | 2.09 | office_seed3_ep4.mp4 |
| ticvla | office_seed3_ep5 | wrong_stop | 2.871 | 1.314 | office_seed3_ep5.mp4 |
| ticvla | office_seed3_ep6 | stuck | 6.622 | 0.329 | office_seed3_ep6.mp4 |
| ticvla | office_seed4_ep0 | high_collision | 2.168 | 0.164 | office_seed4_ep0.mp4 |
| ticvla | office_seed4_ep1 | high_collision | 3.634 | 1.498 | office_seed4_ep1.mp4 |
| ticvla | office_seed4_ep2 | wrong_stop | 3.528 | 0.444 | office_seed4_ep2.mp4 |
| ticvla | office_seed4_ep3 | wrong_stop | 3.013 | 0.444 | office_seed4_ep3.mp4 |
| ticvla | office_seed4_ep4 | stuck | 6.644 | 0.275 | office_seed4_ep4.mp4 |
| ticvla | office_seed4_ep5 | stuck | 6.688 | 0.521 | office_seed4_ep5.mp4 |
| ticvla | office_seed5_ep0 | wrong_stop | 3.426 | 0.827 | office_seed5_ep0.mp4 |
| ticvla | office_seed5_ep1 | high_collision | 4.567 | 1.228 | office_seed5_ep1.mp4 |
| ticvla | office_seed5_ep2 | stuck | 8.213 | 2.022 | office_seed5_ep2.mp4 |
| ticvla | office_seed5_ep3 | stuck | 5.566 | 0.235 | office_seed5_ep3.mp4 |
| ticvla | office_seed5_ep4 | stuck | 5.03 | 0.749 | office_seed5_ep4.mp4 |
| ticvla | office_seed5_ep5 | stuck | 4.576 | 0.927 | office_seed5_ep5.mp4 |
| ticvla | office_seed5_ep6 | stuck | 8.154 | 0.181 | office_seed5_ep6.mp4 |
| ticvla | office_seed6_ep0 | stuck | 6.183 | 0.033 | office_seed6_ep0.mp4 |
| ticvla | office_seed6_ep1 | high_collision | 4.011 | 1.38 | office_seed6_ep1.mp4 |
| ticvla | office_seed6_ep2 | stuck | 4.471 | 0.21 | office_seed6_ep2.mp4 |
| ticvla | office_seed6_ep3 | wrong_stop | 3.668 | 0.256 | office_seed6_ep3.mp4 |
| ticvla | office_seed6_ep4 | wrong_stop | 3.313 | 1.031 | office_seed6_ep4.mp4 |
| ticvla | office_seed6_ep5 | stuck | 4.119 | 1.467 | office_seed6_ep5.mp4 |
| ticvla | office_seed6_ep6 | stuck | 6.873 | 0.966 | office_seed6_ep6.mp4 |
| ticvla | office_seed7_ep0 | wrong_stop | 2.816 | 0.296 | office_seed7_ep0.mp4 |
| ticvla | office_seed7_ep1 | wrong_stop | 2.209 | 1.009 | office_seed7_ep1.mp4 |
| ticvla | office_seed7_ep2 | high_collision | 6.655 | 6.309 | office_seed7_ep2.mp4 |
| ticvla | office_seed7_ep3 | stuck | 8.19 | 0.78 | office_seed7_ep3.mp4 |
| ticvla | office_seed7_ep4 | wrong_stop | 2.587 | 0.356 | office_seed7_ep4.mp4 |
| ticvla | office_seed7_ep5 | high_collision | 2.175 | 0.605 | office_seed7_ep5.mp4 |
| ticvla | office_seed7_ep6 | stuck | 8.659 | 1.853 | office_seed7_ep6.mp4 |
