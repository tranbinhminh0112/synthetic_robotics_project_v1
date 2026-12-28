# Unitree G1 Vision-Language Navigation Lab

Scaffold for the four-stage workflow in `Robotics_AI_Engineering_Report.docx`: (1) benchmark InternVLA-N1-DualVLN, StreamVLN, and TIC-VLA; (2) generate/QC synthetic egocentric data with Cosmos 3 Nano, Gemini, and VIPE; (3) collect and score MuJoCo office-navigation episodes with ROS 2/Nav2 and A* routes; (4) fine-tune DualVLN and post-train a specified navigation policy with PPO in Isaac Lab.

This is scaffolding, not a claim that models, datasets, or evaluations are complete. Model adapters, G1 control, the ROS bridge, scenes, and evaluation contracts still need implementation and validation.

> **Stage 2 report (HTML):** [docs/stage2_report.html](docs/stage2_report.html) — synthetic data pipeline, Cosmos samples, measured costs.
>
> **Stage 1 report (HTML):** [docs/stage1_report.html](docs/stage1_report.html) — goals, architecture, data, how to run, results, failure analysis, typical bugs and lessons.

## Repository map

```
configs/                 versioned profiles, scenes, models, data, evaluation
data/{raw,interim,processed}/ downloads and generated data (git-ignored)
docs/                     architecture, data card, protocols, decisions
outputs/                  checkpoints, metrics, videos (git-ignored)
scripts/                  host setup and source/asset download helpers
src/g1_vln/
  common/                  shared observation/action and manifest contracts
  stage1_benchmark/        adapters, deployment, failure taxonomy
  stage2_synthetic/        Cosmos, Gemini relabel, VIPE, QC
  stage3_simulation/       MuJoCo, ROS bridge, Nav2/A*, logger/scorer
  stage4_training/         SFT/LoRA, PPO interface, Isaac Lab tasks
third_party/               external repositories (git-ignored)
tests/                     contracts and regression checks
```

## Project flow: goals, inputs, and outputs

The project follows four stages. In practice, create a small Stage 3 simulation/evaluation foundation first; the model benchmarks in Stage 1 and synthetic data checks in Stage 2 need a stable scene, controller, episode format, and scorer. Stage 4 depends on accepted training data and a working rollout/evaluation loop.

```text
Stage 3 foundation ──┬──> Stage 1 model benchmark ──┐
                     └──> Stage 2 synthetic data ──┴──> Stage 4 post-training
                              │                              │
                              └──── validated data ──────────┘
```

### Stage 1 — Deploy and benchmark VLN models

**Goal:** run InternVLA-N1-DualVLN, StreamVLN, and TIC-VLA on the same simulated Unitree G1 office tasks. Measure instruction following and identify whether failures come from language grounding, visual perception, action mapping, navigation, or locomotion.

**Inputs:**

- Authorized model checkpoints, tokenizer/config files, and recorded code revisions.
- A running G1 simulation, camera observations, robot state, and a navigation/locomotion controller.
- Versioned office scenes and episode definitions: start pose, natural-language instruction, goal/stop condition, and allowed route constraints.
- A model-specific inference environment and adapter specification. Do not assume the three models use the same observation history or action format.

**Processing:** load each model in its supported environment; convert observations to its expected format; convert its output to a checked waypoint/action; execute closed-loop episodes; log synchronized observations, commands, poses, and outcomes; score all models with the same benchmark protocol.

**Outputs:**

- Model adapters and a record of checkpoint/code/environment revisions.
- Episode rollouts and videos with instruction, observations, predicted actions, and realized trajectory.
- Per-model score table (for example success rate, path efficiency/error, stop accuracy, collisions/falls, and inference latency).
- Failure labels and examples, including perception errors, wrong turns, trajectory deviation, timeout, and unsafe/unstable control.

**Completion gate:** all three policies have reproducible closed-loop runs on a defined set of episodes, and their metrics use the same scorer and documented controller. A single successful inference call does not count as a navigation benchmark.

### Stage 2 — Generate and validate synthetic data

**Goal:** create roughly 10 accepted hours of egocentric navigation video with useful instructions and camera-motion/trajectory labels. Preserve provenance and reject low-quality or inconsistent samples.

**Inputs:**

- Scene/route prompts or seed trajectories, target viewpoints, and generation settings for the Cosmos 3 Nano **Generator** workflow.
- Approved Cosmos checkpoint and required model dependencies.
- Gemini API credentials, model choice, relabeling prompt/schema, rate limits, and review rules.
- VIPE software/checkpoints and the generated clips. VIPE estimates camera geometry/pose; it does not produce G1 joint-control labels.
- Data schema, quality thresholds, and split policy to prevent near-duplicate scene/route leakage across splits.

**Processing:** generate clips; attach source prompt and generation metadata; use Gemini to produce or correct instruction/temporal descriptions in a fixed schema; run VIPE pose/geometry estimation; check video integrity, timestamps, instruction-route agreement, pose continuity, duplicates, and quality; manually review a sample and quarantine failures.

**Outputs:**

- Raw clips and a manifest with unique duration, source prompt, model revisions, timestamps, and license/provenance.
- Relabeled instructions in a versioned schema, linked to clip/time intervals.
- VIPE camera-pose/trajectory outputs and QC reports with accepted/rejected reasons.
- Deduplicated train/validation/test assignments and a dataset card reporting accepted hours and limitations.

**Completion gate:** report the measured accepted unique duration (target about 10 hours), label/pose QC rates, split counts, and provenance. Do not count generated but rejected, duplicate, or unreviewed clips toward the accepted-hours total.

### Stage 3 — Build simulation data collection and evaluation

**Goal:** provide repeatable G1 office-navigation episodes, synchronized data capture, reference routes, and a common evaluator. This is the foundation required by the other stages.

**Inputs:**

- MuJoCo and a documented Unitree G1 model/controller configuration, including joint names, coordinate frames, camera calibration, and reset behavior.
- Versioned office geometry, collision properties, semantic landmarks, map, start/goal poses, and route constraints.
- ROS 2 bridge/topic/frame definitions and clock/timestamp policy. Nav2 and A* configurations for reference planning.
- Episode schema, train/validation/held-out scene and route split, random seeds, and evaluation metric definitions.

**Processing:** load/reset scene and robot; generate a reference path with Nav2/A* using the oracle map/goal; execute either the reference controller or a learned policy; record RGB (and depth if configured), robot/camera pose, state, commanded and realized actions, contacts, timestamps, and termination; replay/score episodes; apply controlled perturbations such as camera noise, obstacles, or start-pose offsets.

**Outputs:**

- Reproducible MuJoCo scenes, robot/controller config, bridge, and route-planner config.
- Episode data in the documented schema plus synchronized video/pose/action logs.
- Oracle/reference trajectories and episode manifests with scene, seed, split, and software revisions.
- A deterministic scorer, baseline metrics, failure/termination labels, and held-out robustness scenarios.

**Completion gate:** reset, collect, replay, and score the same seeded episode reproducibly. Keep the oracle branch (which may see the map/goal) separate from learned-policy observations to avoid leaking target information.

### Stage 4 — Fine-tune and post-train

**Goal:** fine-tune DualVLN on validated synthetic and simulated navigation examples (the project description targets roughly 12 hours), then assess whether PPO improves a precisely defined policy component under simulation perturbations.

**Inputs:**

- Stage 2 and Stage 3 datasets with provenance, QC status, stable schemas, and train/validation/held-out splits.
- A pinned pretrained DualVLN checkpoint and its supported training environment.
- A declaration of trainable modules (for example LoRA adapters or a navigation head), training configuration, and checkpoint-selection rule.
- Isaac Lab task/environment, G1 control interface, rollout storage, action distribution/log-probabilities, reward terms, and baseline policy. PPO requires a policy interface that can score sampled actions; do not assume the entire VLA can be optimized by PPO without this interface.

**Processing:** validate/convert dataset samples; run a small training pilot; fine-tune and select a checkpoint using validation only; connect the selected policy component to Isaac Lab rollouts; collect PPO data and update the declared component; compare baseline, SFT, and PPO policies on locked held-out episodes and perturbations.

**Outputs:**

- Reproducible SFT/LoRA config, training logs, selected checkpoint/adapter, and trainable-module report.
- PPO task and reward specification, rollout/update logs, and checkpoint with its exact policy scope recorded.
- Paired baseline/SFT/PPO results on the same held-out scenarios, robustness breakdown, and representative success/failure videos.
- Final experiment manifest recording code/model revisions, data versions, seeds, hardware, and scorer version.

**Completion gate:** report measured held-out results against the pretrained and SFT baselines, with the PPO-updated module named explicitly. Claim improvement only when the locked evaluation supports it; otherwise report the result as inconclusive or degraded.

### Shared episode record

Every collected/evaluated episode should be traceable to its instruction, scene and revision, split, seed, start/goal definition, timestamps, camera calibration and coordinate convention, observation/video references, robot state, commanded and realized actions, termination reason, model/checkpoint revision, planner/controller config, and QC status. Keep secrets such as API keys and access tokens outside the data and experiment manifests.

## Software to install

For the detailed Stage 1 download and benchmark setup, start with [stage1/README.md](stage1/README.md). It documents separate environments per model and the prerequisites for a common G1 evaluation.

### Host software

- Ubuntu x86_64; choose an OS supported by the selected ROS 2 and Isaac Sim releases. ROS Jazzy is commonly paired with Ubuntu 24.04; verify current compatibility before installing.
- NVIDIA driver and supported NVIDIA GPU for model inference, Cosmos, and Isaac Sim/Lab. Check architecture/VRAM against each model and compiled extension.
- Git, Git LFS, SSH, curl, wget, unzip, rsync, tmux, FFmpeg/ffprobe, GCC/G++, CMake, Ninja, pkg-config.
- Miniforge/Conda or another environment manager; uv is optional.
- Docker Engine and NVIDIA Container Toolkit if using containers.
- ROS 2, rosdep, colcon, Nav2, RViz2, rosbag2, tf2 tools, and BehaviorTree.CPP.
- MuJoCo and Unitree G1 MuJoCo assets/controller references.
- Isaac Sim and compatible Isaac Lab release for Stage 4.
- Blender for scene authoring; Open3D or MeshLab for mesh/point-cloud inspection.

Official pages: [ROS 2](https://docs.ros.org/en/jazzy/Installation.html), [Nav2](https://docs.nav2.org/), [MuJoCo](https://mujoco.readthedocs.io/), [Unitree MuJoCo](https://github.com/unitreerobotics/unitree_mujoco), [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab), [Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [Docker](https://docs.docker.com/engine/install/ubuntu/), [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), [Miniforge](https://github.com/conda-forge/miniforge), [uv](https://docs.astral.sh/uv/), [FFmpeg](https://ffmpeg.org/download.html).

### Project repositories and Python libraries

Run `./scripts/download_repositories.sh` to clone upstream code into `third_party/`. It does not install dependencies. Pin commits/tags before experiments and create separate environments as upstream instructions require:

- [InternNav](https://github.com/InternRobotics/InternNav) (DualVLN), [StreamVLN](https://github.com/InternRobotics/StreamVLN), [TIC-VLA](https://github.com/ucla-mobility/TIC-VLA)
- [Cosmos](https://github.com/NVIDIA/cosmos), [VIPE](https://github.com/nv-tlabs/vipe)
- [Habitat-Sim](https://github.com/facebookresearch/habitat-sim), [Habitat-Lab](https://github.com/facebookresearch/habitat-lab) when needed for original-protocol reproduction

Likely Python packages include PyTorch/torchvision, Transformers, Accelerate, Hugging Face Hub, PEFT, OpenCV, NumPy, SciPy, Pillow, PyYAML, pandas, and one storage format such as HDF5 or Zarr. Install against each upstream project's pinned Python/PyTorch/CUDA requirements. Cosmos, VIPE, Habitat, ROS, and Isaac may have compiled/runtime-specific dependencies. Gemini relabeling needs the `google-genai` client and API credentials.

### Accounts, approvals, and data access

- Hugging Face account/token. Gated checkpoints require approval and accepting their terms.
- Google AI Studio or Vertex AI credentials, quota, and billing for Gemini API use.
- Complete the access/license process for Matterport3D/HM3D or other scene datasets. This repository does not redistribute those assets.
- NGC credentials only for workflows that explicitly require an NGC resource.

## Download workflow

```bash
cp configs/downloads.env.example configs/downloads.env
# Add Hugging Face model/dataset IDs that you are authorized to download.
./scripts/setup_ubuntu_host.sh           # preview packages
sudo ./scripts/setup_ubuntu_host.sh --install
./scripts/download_repositories.sh
huggingface-cli login                    # or hf auth login
./scripts/download_hf_assets.sh
```

The HF manifest starts empty by design. Suggested model/dataset IDs are listed as comments in `configs/downloads.env.example`; enable only the ones you need after accepting their terms. Large checkpoints/datasets may need hundreds of GB; inspect IDs and storage before download. Scene datasets requiring application/click-through terms must be obtained from their official source. Never commit assets, credentials, or generated videos.

## Suggested implementation order

Build the Stage 3 minimum first: G1 scene/reset, synchronized camera/pose/action logger, reference-route generation, and scorer. Then integrate three Stage 1 models through independent adapters. Add synthetic generation with provenance/QC. For Stage 4 record exact trainable modules; PPO needs rollout/action log-probability interfaces and a defined reward. A navigation command does not replace a humanoid balance/locomotion controller.

Before publishing results, lock code/model revisions, environment versions, data splits, seeds, scorer version, and perturbations. Separate planned targets from measured results.


