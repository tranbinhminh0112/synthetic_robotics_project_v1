# Step 1.4 — episodes and the frozen test set

commit: 7a309094208b (main, dirty)
run: `20261007_180509`  seed: 0

- `episodes/manifest_train.jsonl` — 18 episodes, sha256 `b265653e2f51b630ccbf68dd9ad1f86b480e1c99ed1ed2ddbf3da609fd0e40bc`
- `episodes/manifest_test.jsonl` — 10 episodes, sha256 `e7f16b6e068b6c4f3d736c168301fc724b032c6cca3d7e23f19924ba53b01460`

| episode | layout | goal | optimal | tortuosity | instruction |
|---|---|---|---|---|---|
| office_seed2_ep0 | office_seed2 | manager_office | 10.64 m | 1.24 | Walk from the corridor along the corridor, go to the manager office and stop inside it. |
| office_seed2_ep1 | office_seed2 | room_1_desk_1 | 10.11 m | 1.19 | Walk from the manager office along the corridor, go into the reception and stop next to the desk. |
| office_seed2_ep2 | office_seed2 | room_1_cabinet_1 | 8.57 m | 1.19 | Walk from the manager office along the corridor, go into the reception and stop next to the cabinet. |
| office_seed2_ep3 | office_seed2 | room_2_desk_0 | 12.23 m | 1.30 | Walk from the corridor along the corridor, go into the manager office and stop next to the desk. |
| office_seed2_ep4 | office_seed2 | room_1_desk_0 | 11.69 m | 1.97 | Walk from the kitchen along the corridor, go into the reception and stop next to the desk. |
| office_seed3_ep0 | office_seed3 | room_1_desk_0 | 11.50 m | 1.56 | Walk from the reception along the corridor, go into the meeting room and stop next to the desk. |
| office_seed3_ep1 | office_seed3 | storage_room | 13.01 m | 1.53 | Walk from the meeting room along the corridor, go to the storage room and stop inside it. |
| office_seed3_ep2 | office_seed3 | reception | 10.60 m | 1.36 | Walk from the corridor along the corridor, go to the reception and stop inside it. |
| office_seed3_ep3 | office_seed3 | meeting_room | 12.65 m | 1.50 | Walk from the reception along the corridor, go to the meeting room and stop inside it. |
| office_seed3_ep4 | office_seed3 | room_1_desk_1 | 7.85 m | 1.22 | Walk from the corridor along the corridor, go into the meeting room and stop next to the desk. |

| check | result |
|---|---|
| test_episode_count | PASS |
| all_have_reference_path | PASS |
| lengths_in_band | PASS |
| not_straight_lines | PASS |
| all_have_instructions | PASS |
| test_layouts_disjoint_from_train | PASS |
