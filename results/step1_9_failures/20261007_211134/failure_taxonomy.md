# Stage 1 — failure taxonomy

Five labels are decided from the logs. Two cannot be: whether the model misunderstood the instruction, and whether it misread what it saw. Those are left blank in `results/failure_labels.csv` for a person to fill in after watching the videos.

| policy | high_collision | off_route | stuck | success | wrong_stop |
|---|---|---|---|---|---|
| oracle | 0 | 0 | 0 | 10 | 0 |
| internvla | 1 | 0 | 6 | 0 | 3 |
| streamvln | 2 | 1 | 4 | 0 | 3 |
| ticvla | 0 | 0 | 10 | 0 | 0 |

## How the automatic labels are decided

First match wins, physical causes first, because a fall is what ended the episode even if the robot was also off route.

| label | rule |
|---|---|
| `fell` | mjlab's `fell_over` termination fired (base past 70°) |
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
| internvla | office_seed2_ep0 | stuck | 6.188 | 1.488 | office_seed2_ep0.mp4 |
| internvla | office_seed2_ep1 | wrong_stop | 8.801 | 1.472 | office_seed2_ep1.mp4 |
| internvla | office_seed2_ep2 | stuck | 5.859 | 1.395 | office_seed2_ep2.mp4 |
| internvla | office_seed2_ep3 | stuck | 9.021 | 0.492 | office_seed2_ep3.mp4 |
| internvla | office_seed2_ep4 | high_collision | 7.124 | 1.213 | office_seed2_ep4.mp4 |
| internvla | office_seed3_ep0 | wrong_stop | 4.375 | 2.333 | office_seed3_ep0.mp4 |
| internvla | office_seed3_ep1 | stuck | 8.655 | 0.275 | office_seed3_ep1.mp4 |
| internvla | office_seed3_ep2 | stuck | 2.146 | 0.64 | office_seed3_ep2.mp4 |
| internvla | office_seed3_ep3 | wrong_stop | 8.812 | 1.321 | office_seed3_ep3.mp4 |
| internvla | office_seed3_ep4 | stuck | 6.167 | 0.336 | office_seed3_ep4.mp4 |
| streamvln | office_seed2_ep0 | high_collision | 4.77 | 1.263 | office_seed2_ep0.mp4 |
| streamvln | office_seed2_ep1 | stuck | 5.424 | 0.403 | office_seed2_ep1.mp4 |
| streamvln | office_seed2_ep2 | wrong_stop | 6.404 | 0.082 | office_seed2_ep2.mp4 |
| streamvln | office_seed2_ep3 | high_collision | 4.442 | 1.812 | office_seed2_ep3.mp4 |
| streamvln | office_seed2_ep4 | stuck | 4.602 | 0.353 | office_seed2_ep4.mp4 |
| streamvln | office_seed3_ep0 | wrong_stop | 2.864 | 0.226 | office_seed3_ep0.mp4 |
| streamvln | office_seed3_ep1 | stuck | 8.21 | 0.197 | office_seed3_ep1.mp4 |
| streamvln | office_seed3_ep2 | wrong_stop | 3.883 | 1.469 | office_seed3_ep2.mp4 |
| streamvln | office_seed3_ep3 | stuck | 5.902 | 0.765 | office_seed3_ep3.mp4 |
| streamvln | office_seed3_ep4 | off_route | 4.236 | 2.66 | office_seed3_ep4.mp4 |
| ticvla | office_seed2_ep0 | stuck | 5.941 | 4.876 | office_seed2_ep0.mp4 |
| ticvla | office_seed2_ep1 | stuck | 5.498 | 0.49 | office_seed2_ep1.mp4 |
| ticvla | office_seed2_ep2 | stuck | 4.838 | 0.728 | office_seed2_ep2.mp4 |
| ticvla | office_seed2_ep3 | stuck | 4.102 | 1.501 | office_seed2_ep3.mp4 |
| ticvla | office_seed2_ep4 | stuck | 2.73 | 0.322 | office_seed2_ep4.mp4 |
| ticvla | office_seed3_ep0 | stuck | 6.111 | 0.579 | office_seed3_ep0.mp4 |
| ticvla | office_seed3_ep1 | stuck | 8.197 | 0.206 | office_seed3_ep1.mp4 |
| ticvla | office_seed3_ep2 | stuck | 8.357 | 7.494 | office_seed3_ep2.mp4 |
| ticvla | office_seed3_ep3 | stuck | 6.268 | 1.388 | office_seed3_ep3.mp4 |
| ticvla | office_seed3_ep4 | stuck | 9.267 | 9.026 | office_seed3_ep4.mp4 |
