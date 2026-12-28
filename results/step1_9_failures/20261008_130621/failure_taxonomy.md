# Stage 1 — failure taxonomy

Five labels are decided from the logs. Two cannot be: whether the model misunderstood the instruction, and whether it misread what it saw. Those are left blank in `results/failure_labels.csv` for a person to fill in after watching the videos.

| policy | high_collision | off_route | reached_not_stopped | stuck | success | timeout | wrong_stop |
|---|---|---|---|---|---|---|---|
| oracle | 0 | 0 | 0 | 0 | 6 | 0 | 0 |
| internvla | 0 | 1 | 0 | 1 | 0 | 1 | 3 |
| streamvln | 0 | 3 | 1 | 0 | 0 | 0 | 2 |
| ticvla | 5 | 0 | 0 | 0 | 0 | 0 | 1 |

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
| internvla | office_seed2_ep0 | stuck | 4.125 | 1.971 | office_seed2_ep0.mp4 |
| internvla | office_seed3_ep0 | wrong_stop | 5.524 | 0.268 | office_seed3_ep0.mp4 |
| internvla | office_seed4_ep0 | off_route | 5.105 | 3.619 | office_seed4_ep0.mp4 |
| internvla | office_seed5_ep1 | timeout | 6.676 | 2.011 | office_seed5_ep1.mp4 |
| internvla | office_seed6_ep1 | wrong_stop | 6.647 | 0.237 | office_seed6_ep1.mp4 |
| internvla | office_seed7_ep1 | wrong_stop | 3.575 | 1.873 | office_seed7_ep1.mp4 |
| streamvln | office_seed2_ep0 | wrong_stop | 4.498 | 2.413 | office_seed2_ep0.mp4 |
| streamvln | office_seed3_ep0 | off_route | 5.942 | 4.521 | office_seed3_ep0.mp4 |
| streamvln | office_seed4_ep0 | off_route | 5.013 | 3.646 | office_seed4_ep0.mp4 |
| streamvln | office_seed5_ep1 | wrong_stop | 4.488 | 1.845 | office_seed5_ep1.mp4 |
| streamvln | office_seed6_ep1 | off_route | 5.248 | 3.409 | office_seed6_ep1.mp4 |
| streamvln | office_seed7_ep1 | reached_not_stopped | 1.962 | 0.711 | office_seed7_ep1.mp4 |
| ticvla | office_seed2_ep0 | high_collision | 3.393 | 2.673 | office_seed2_ep0.mp4 |
| ticvla | office_seed3_ep0 | high_collision | 3.903 | 1.477 | office_seed3_ep0.mp4 |
| ticvla | office_seed4_ep0 | high_collision | 2.168 | 0.164 | office_seed4_ep0.mp4 |
| ticvla | office_seed5_ep1 | high_collision | 4.567 | 1.228 | office_seed5_ep1.mp4 |
| ticvla | office_seed6_ep1 | high_collision | 4.011 | 1.38 | office_seed6_ep1.mp4 |
| ticvla | office_seed7_ep1 | wrong_stop | 2.209 | 1.009 | office_seed7_ep1.mp4 |
