# Architecture and stage contracts

## Control boundary

The VLN model interprets instructions and observations. A navigation adapter converts model-specific outputs into validated waypoints or velocity commands. A separate G1 locomotion controller handles balance and joint control. Keep a ground-truth oracle branch for reference routes/scoring, and prevent oracle goals/maps from leaking into learned-policy inputs.

## Stage deliverables

- **Stage 1:** pinned model revisions, per-model input/output adapters, closed-loop rollouts, common metrics, categorized failures.
- **Stage 2:** source/video/instruction/pose provenance, unique accepted duration, relabel review, VIPE pose quality checks, and split assignment.
- **Stage 3:** versioned MuJoCo scenes, ROS 2 topic/frame contract, Nav2/A* planner config, synchronized RGB/pose/action episodes, deterministic scorer.
- **Stage 4:** data manifest, trainable-module declaration, SFT checkpoints, PPO rollout/action-likelihood contract, reward components, and held-out robustness report.

Each episode should identify instruction, scene revision, split, seed, timestamps, camera calibration, coordinate convention, observation/action references, termination reason, model/checkpoint revision, planner/controller configuration, and QC status. Keep credentials outside manifests.

