# Step 1.2 — G1 driven through an office layout

commit: 7a309094208b (main, dirty)
run: `20261007_175647`  seed: 0
layout: `office_seed2`  checkpoint: `model_6900.pt`

| waypoint | reached at |
|---|---|
| door:kitchen (x=4.6) | **not reached** |
| door:manager_office (x=9.7) | **not reached** |
| corridor_end (x=13.5) | **not reached** |

duration 150.0 s, path 3.35 m, max tilt 1.8°, min clearance 0.900 m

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
