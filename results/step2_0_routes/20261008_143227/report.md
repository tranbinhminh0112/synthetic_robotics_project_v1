# Step 1.4 — episodes and the frozen test set

commit: c1ed6d39229f (main, dirty)
run: `20261008_143227`  seed: 0

- `episodes/stage2/manifest_train.jsonl` — 292 episodes, sha256 `48ad512c050a64c421682e5babcabfa26885517b257147df88b109ba6f5a8be0`

| episode | layout | goal | optimal | tortuosity | instruction |
|---|---|---|---|---|---|

| check | result |
|---|---|
| test_episode_count | PASS |
| all_have_reference_path | PASS |
| lengths_in_band | PASS |
| not_straight_lines | PASS |
| all_have_instructions | PASS |
| test_layouts_disjoint_from_train | PASS |
