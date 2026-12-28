# Step 1.3 — egocentric RGB-D camera on the G1

commit: 7a309094208b (main, dirty)
run: `20261007_175030`  seed: 0
camera `head_rgbd` on `torso_link`, 640x480, fovy 90.0° (fovx 106.3°), pitch 0.0°

far clipping plane 225.0 m; pixels at that value are no-return, as on a real depth sensor

| frame | t | cam height | heading off | depth centre | expected | depth min/max | valid | no-return |
|---|---|---|---|---|---|---|---|---|
| frame_00 | 2.0 s | 1.141 m | 0.9° | 15.48 m | 15.48 m | 0.70 / 15.50 m | 100.0% | 16.3% |
| frame_01 | 4.0 s | 1.145 m | 4.5° | 11.39 m | 11.19 m | 0.63 / 14.74 m | 100.0% | 17.9% |
| frame_02 | 6.0 s | 1.145 m | 4.6° | 13.20 m | 13.46 m | 0.65 / 13.98 m | 100.0% | 25.3% |
| frame_03 | 8.0 s | 1.140 m | 2.8° | 13.14 m | 13.14 m | 0.96 / 13.18 m | 100.0% | 24.8% |
| frame_04 | 10.0 s | 1.143 m | 1.4° | 12.34 m | 12.34 m | 0.60 / 12.39 m | 100.0% | 15.2% |
| frame_05 | 12.0 s | 1.144 m | 5.2° | 11.64 m | 11.64 m | 0.53 / 11.68 m | 100.0% | 15.6% |
| frame_06 | 14.0 s | 1.144 m | 5.0° | 10.06 m | 9.83 m | 0.45 / 10.86 m | 100.0% | 15.4% |
| frame_07 | 16.0 s | 1.142 m | 1.2° | 10.02 m | 10.02 m | 0.47 / 10.11 m | 100.0% | 15.1% |
| frame_08 | 18.0 s | 1.141 m | 1.5° | 9.27 m | 9.27 m | 0.43 / 9.37 m | 100.0% | 15.8% |
| frame_09 | 20.0 s | 1.146 m | 5.3° | 8.48 m | 8.48 m | 0.40 / 8.54 m | 100.0% | 15.9% |

| check | result |
|---|---|
| enough_frames | PASS |
| camera_faces_heading | PASS |
| depth_in_metres_range | PASS |
| depth_mostly_valid | PASS |
| no_return_bounded | PASS |
| depth_matches_geometry | PASS |
