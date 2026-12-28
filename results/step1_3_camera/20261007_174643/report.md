# Step 1.3 — egocentric RGB-D camera on the G1

commit: 7a309094208b (main, dirty)
run: `20261007_174643`  seed: 0
camera `head_rgbd` on `torso_link`, 640x480, fovy 90.0° (fovx 106.3°), pitch 0.0°

far clipping plane 225.0 m; pixels at that value are no-return, as on a real depth sensor

| frame | t | cam height | heading off | depth centre | expected | depth min/max | valid | no-return |
|---|---|---|---|---|---|---|---|---|
| frame_00 | 2.0 s | 1.145 m | 5.9° | 12.53 m | 12.79 m | 0.71 / 15.40 m | 100.0% | 15.1% |
| frame_01 | 4.0 s | 1.143 m | 4.2° | 14.55 m | 14.55 m | 0.71 / 14.59 m | 100.0% | 17.7% |
| frame_02 | 6.0 s | 1.142 m | 1.6° | 13.72 m | 13.72 m | 0.74 / 13.76 m | 100.0% | 26.8% |
| frame_03 | 8.0 s | 1.145 m | 3.1° | 12.57 m | 12.35 m | 0.74 / 12.91 m | 100.0% | 20.0% |
| frame_04 | 10.0 s | 1.142 m | 2.2° | 11.99 m | 11.99 m | 0.67 / 12.01 m | 100.0% | 14.0% |
| frame_05 | 12.0 s | 1.145 m | 6.3° | 11.20 m | 11.19 m | 0.62 / 11.22 m | 100.0% | 14.4% |
| frame_06 | 14.0 s | 1.142 m | 2.7° | 10.34 m | 10.34 m | 0.65 / 10.38 m | 100.0% | 15.0% |
| frame_07 | 16.0 s | 1.144 m | 2.9° | 9.54 m | 9.54 m | 0.69 / 9.60 m | 100.0% | 15.3% |
| frame_08 | 18.0 s | 1.144 m | 2.4° | 8.67 m | 8.67 m | 0.67 / 8.74 m | 100.0% | 14.8% |
| frame_09 | 20.0 s | 1.142 m | 3.4° | 7.79 m | 7.79 m | 0.61 / 7.82 m | 100.0% | 14.9% |

| check | result |
|---|---|
| enough_frames | PASS |
| camera_faces_heading | PASS |
| depth_in_metres_range | PASS |
| depth_mostly_valid | PASS |
| no_return_bounded | PASS |
| depth_matches_geometry | PASS |
