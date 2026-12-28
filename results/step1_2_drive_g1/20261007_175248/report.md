# Step 1.2 — G1 driven through an office layout

commit: 7a309094208b (main, dirty)
run: `20261007_175248`  seed: 0
layout: `office_seed0`  checkpoint: `model_6600.pt`

| waypoint | reached at |
|---|---|
| door:kitchen (x=4.8) | **not reached** |
| door:lab_room (x=11.6) | **not reached** |
| corridor_end (x=16.1) | **not reached** |

duration 150.0 s, path 3.55 m, max tilt 2.7°, min clearance 0.828 m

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
