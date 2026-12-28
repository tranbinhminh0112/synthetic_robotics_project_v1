# Stage 2 step 5 — instruction relabelling

commit: c1ed6d39229f (main, dirty)
run: `20261008_140515`  seed: 0  mode: mock  model: mock:mock_responses.yaml

clips 3, judged 3, accepted 1, rejected 2, rejection rate 0.6667

| primary reason | count | rate |
|---|---|---|
| hallucinated_entity | 1 | 0.3333 |
| goal_not_mentioned | 1 | 0.3333 |

| clip | accepted | reason | instruction |
|---|---|---|---|
| office_seed0_ep0 | False | goal_not_mentioned | Continue along the corridor and turn left into the last doorway, then stop once you are inside the room. |
| office_seed0_ep1 | True | None | Walk straight down the long corridor, passing the doorways on both sides, then turn left through the door near the end into the manager office and stop just inside it. |
| office_seed0_ep3 | False | hallucinated_entity | Turn around and walk down the hallway past the sofa and the potted plant, continue past the reception, then turn right into the kitchen and stop by the desk. |
