# Step 1.2 — G1 driven through an office layout

commit: 7a309094208b (main, dirty)
run: `20261007_175448`  seed: 0
layout: `office_seed1`  checkpoint: `model_6750.pt`

| waypoint | reached at |
|---|---|
| door:open_office (x=3.7) | **not reached** |
| door:lounge (x=7.0) | **not reached** |
| corridor_end (x=15.4) | **not reached** |

duration 150.0 s, path 2.41 m, max tilt 2.2°, min clearance 0.900 m

| check | result |
|---|---|
| no_early_termination | PASS |
| all_waypoints_reached | FAIL |
| upright | PASS |
| root_height_maintained | PASS |
| no_wall_penetration | PASS |
| kept_wall_clearance | PASS |
| video_shows_scene | PASS |
| robot_visible_to_camera | PASS |
