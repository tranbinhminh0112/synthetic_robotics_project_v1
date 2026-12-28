# Step 1.4 — episodes and the frozen test set

commit: c1ed6d39229f (main, dirty)
run: `20261008_115955`  seed: 0

- `episodes/manifest_train.jsonl` — 14 episodes, sha256 `4249879d4a44d0564c96b9d2f022714bf217e1c0d5a646b9d97543933322146a`
- `episodes/manifest_test.jsonl` — 41 episodes, sha256 `56f5973c74c3beb32996427221864518248c0727768ce319d7a17b4ac6974759`

| episode | layout | goal | optimal | tortuosity | instruction |
|---|---|---|---|---|---|
| office_seed2_ep0 | office_seed2 | room_2_desk_0 | 5.62 m | 1.31 | Walk along the corridor, then go into the manager office and stop next to the desk. |
| office_seed2_ep1 | office_seed2 | reception | 9.74 m | 1.55 | Leave the kitchen, follow the corridor, then go to the reception and stop inside it. |
| office_seed2_ep2 | office_seed2 | reception | 6.76 m | 1.42 | Walk along the corridor, then go to the reception and stop inside it. |
| office_seed2_ep3 | office_seed2 | manager_office | 5.27 m | 1.37 | Walk along the corridor, then go to the manager office and stop inside it. |
| office_seed2_ep4 | office_seed2 | room_2_desk_0 | 7.82 m | 1.44 | Walk along the corridor, then go into the manager office and stop next to the desk. |
| office_seed2_ep5 | office_seed2 | manager_office | 7.88 m | 1.27 | Walk along the corridor, then go to the manager office and stop inside it. |
| office_seed2_ep6 | office_seed2 | kitchen | 8.92 m | 1.25 | Leave the manager office, follow the corridor, then go to the kitchen and stop inside it. |
| office_seed3_ep0 | office_seed3 | reception | 7.94 m | 1.46 | Walk along the corridor, then go to the reception and stop inside it. |
| office_seed3_ep1 | office_seed3 | storage_room | 10.02 m | 1.25 | Leave the reception, follow the corridor, then go to the storage room and stop inside it. |
| office_seed3_ep2 | office_seed3 | room_0_desk_0 | 10.21 m | 1.31 | Leave the reception, follow the corridor, then go into the storage room and stop next to the desk. |
| office_seed3_ep3 | office_seed3 | meeting_room | 8.89 m | 2.02 | Walk along the corridor, then go to the meeting room and stop inside it. |
| office_seed3_ep4 | office_seed3 | storage_room | 10.59 m | 1.54 | Leave the reception, follow the corridor, then go to the storage room and stop inside it. |
| office_seed3_ep5 | office_seed3 | meeting_room | 12.13 m | 1.67 | Walk along the corridor, then go to the meeting room and stop inside it. |
| office_seed3_ep6 | office_seed3 | room_0_desk_0 | 9.04 m | 1.30 | Leave the reception, follow the corridor, then go into the storage room and stop next to the desk. |
| office_seed4_ep0 | office_seed4 | room_2_desk_0 | 9.57 m | 1.28 | Walk along the corridor, then go into the lounge and stop next to the desk. |
| office_seed4_ep1 | office_seed4 | room_2_desk_0 | 9.03 m | 1.29 | Walk along the corridor, then go into the lounge and stop next to the desk. |
| office_seed4_ep2 | office_seed4 | reception | 10.58 m | 1.67 | Walk along the corridor, then go to the reception and stop inside it. |
| office_seed4_ep3 | office_seed4 | reception | 13.08 m | 1.53 | Walk along the corridor, then go to the reception and stop inside it. |
| office_seed4_ep4 | office_seed4 | lounge | 11.10 m | 1.59 | Leave the reception, follow the corridor, then go to the lounge and stop inside it. |
| office_seed4_ep5 | office_seed4 | lounge | 10.80 m | 1.57 | Leave the reception, follow the corridor, then go to the lounge and stop inside it. |
| office_seed5_ep0 | office_seed5 | lab_room | 8.47 m | 2.01 | Walk along the corridor, then go to the lab room and stop inside it. |
| office_seed5_ep1 | office_seed5 | lab_room | 13.06 m | 1.58 | Walk along the corridor, then go to the lab room and stop inside it. |
| office_seed5_ep2 | office_seed5 | lounge | 9.56 m | 1.54 | Leave the storage room, follow the corridor, then go to the lounge and stop inside it. |
| office_seed5_ep3 | office_seed5 | storage_room | 8.89 m | 1.45 | Leave the lounge, follow the corridor, then go to the storage room and stop inside it. |
| office_seed5_ep4 | office_seed5 | room_3_desk_0 | 11.10 m | 1.67 | Leave the lab room, follow the corridor, then go into the lounge and stop next to the desk. |
| office_seed5_ep5 | office_seed5 | room_0_cabinet_0 | 10.38 m | 2.37 | Leave the lounge, follow the corridor, then go into the kitchen and stop next to the cabinet. |
| office_seed5_ep6 | office_seed5 | room_1_desk_0 | 10.75 m | 1.24 | Leave the kitchen, follow the corridor, then go into the lab room and stop next to the desk. |
| office_seed6_ep0 | office_seed6 | room_1_cabinet_0 | 8.00 m | 1.28 | Leave the copy room, follow the corridor, then go into the storage room and stop next to the cabinet. |
| office_seed6_ep1 | office_seed6 | kitchen | 9.96 m | 1.50 | Walk along the corridor, then go to the kitchen and stop inside it. |
| office_seed6_ep2 | office_seed6 | server_room | 6.56 m | 1.24 | Leave the lab room, follow the corridor, then go to the server room and stop inside it. |
| office_seed6_ep3 | office_seed6 | storage_room | 12.42 m | 1.21 | Walk along the corridor, then go to the storage room and stop inside it. |
| office_seed6_ep4 | office_seed6 | room_0_cabinet_0 | 9.97 m | 1.28 | Walk along the corridor, then go into the copy room and stop next to the cabinet. |
| office_seed6_ep5 | office_seed6 | kitchen | 9.05 m | 1.52 | Walk along the corridor, then go to the kitchen and stop inside it. |
| office_seed6_ep6 | office_seed6 | server_room | 9.40 m | 1.26 | Leave the lab room, follow the corridor, then go to the server room and stop inside it. |
| office_seed7_ep0 | office_seed7 | room_1_desk_0 | 13.95 m | 1.48 | Walk along the corridor, then go into the open office and stop next to the desk. |
| office_seed7_ep1 | office_seed7 | open_office | 8.22 m | 1.23 | Walk along the corridor, then go to the open office and stop inside it. |
| office_seed7_ep2 | office_seed7 | room_3_desk_0 | 6.32 m | 1.20 | Walk along the corridor, then go into the lab room and stop next to the desk. |
| office_seed7_ep3 | office_seed7 | lab_room | 11.28 m | 1.45 | Leave the open office, follow the corridor, then go to the lab room and stop inside it. |
| office_seed7_ep4 | office_seed7 | open_office | 13.17 m | 1.17 | Walk along the corridor, then go to the open office and stop inside it. |
| office_seed7_ep5 | office_seed7 | room_1_desk_0 | 14.56 m | 1.46 | Walk along the corridor, then go into the open office and stop next to the desk. |
| office_seed7_ep6 | office_seed7 | room_0_desk_0 | 9.85 m | 1.22 | Leave the lab room, follow the corridor, then go into the copy room and stop next to the desk. |

| check | result |
|---|---|
| test_episode_count | FAIL |
| all_have_reference_path | PASS |
| lengths_in_band | PASS |
| not_straight_lines | PASS |
| all_have_instructions | PASS |
| test_layouts_disjoint_from_train | PASS |
