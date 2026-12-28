# Stage 1 — Download, setup, and benchmark the VLN models

This guide downloads the code/checkpoints for InternVLA-N1 DualVLN, StreamVLN, and TIC-VLA, then explains setup and evaluation.

> The upstream projects use different Python stacks and simulation protocols. Keep environments separate. Downloading the models does not create a common Unitree G1 runner: the Stage 3 MuJoCo scene, locomotion controller, camera/pose/action bridge, and evaluator are prerequisites for the final G1 comparison.

## Goal and evaluation plan

Stage 1 should deliver pinned code/checkpoints, a smoke inference for each model, one adapter per model, closed-loop G1 episodes through the same controller, a shared metrics table, and labeled failures.

Use two passes:

1. **Upstream smoke/reproduction:** use each project's own environment and supported benchmark to prove the model installation works.
2. **Common G1 benchmark:** run all models through adapters in the Stage 3 G1 office simulation using identical episodes and scorer.

Results from Habitat or Isaac Sim are not directly comparable to custom MuJoCo/G1 results.

## Run the prepared local StreamVLN setup

The Linux x86_64 Python 3.9 / PyTorch 2.1.2+cu121 environment bundle copied from the T5 EVO drive is stored at `stage1/offline_bundle/streamvln-linux-x86_64-py39/`. The workspace already contains the pinned StreamVLN and Habitat-Lab source, StreamVLN checkpoint, R2R/RxR episode files, and small Habitat smoke-test scenes. Do not download those again for StreamVLN development.

Keep the bundled environment as the reproducible source, then create the separate Blackwell-compatible clone. The bundle's PyTorch 2.1.2+cu121 cannot execute CUDA kernels on this workstation's RTX PRO 6000 Blackwell (`sm_120`):

```bash
./stage1/scripts/install_streamvln_offline_env.sh
bash stage1/scripts/setup_streamvln_blackwell_env.sh
./stage1/scripts/run_streamvln_sample_eval.sh
```

The sample runner uses `data/raw/stage1/streamvln/` and the existing R2R `val_unseen` split by default. Its model and CUDA loading passed, but a navigation episode cannot run until matching Matterport3D scenes are installed. The current Habitat test scenes do not match those episodes. This Matterport dependency is intentionally set aside for the current project target. See [LOCAL_RUNTIME.md](LOCAL_RUNTIME.md) for the complete audit and blockers.

**Current readiness:** a one-frame InternVLA-N1 DualVLN sample inference now runs on the RTX PRO 6000 Blackwell and returns four right-turn action tokens. This only verifies model inference: the bundled RGB sample has no aligned depth, so the runner supplies a clearly marked placeholder and cannot be used to score navigation. Full Habitat episodes and the shared Unitree G1 benchmark are still outstanding. StreamVLN's current R2R sample requires Matterport3D scenes; TIC-VLA's Isaac Sim office run still crashes in RTX rendering before an episode starts. See [LOCAL_RUNTIME.md](LOCAL_RUNTIME.md) for evidence and limits.

### Create the project-local InternNav environment

InternNav uses a separate Python stack. This setup installs its environment under `stage1/envs/internnav-vln/` and leaves existing Conda environments untouched:

```bash
bash stage1/scripts/setup_internnav_project_env.sh
source /home/ubuntu/miniforge3/etc/profile.d/conda.sh
conda activate "$PWD/stage1/envs/internnav-vln"
python -c 'import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "GPU unavailable")'
```

It uses Python 3.10 and PyTorch 2.7.1/cu128 for Blackwell sm_120, installs InternNav's pinned package requirements, then fetches the matching FlashAttention wheel used by InternVLA-N1 inference. The official wheel is hosted on GitHub; if that host is unreachable during setup, rerun the command once network access is restored. CUDA device checks must run from a normal workstation shell with `/dev/nvidia*` access; the restricted Codex sandbox hides those device nodes.

### Run one InternVLA-N1 DualVLN sample inference

The local checkpoint and upstream RGB-only sample are already present. The runner uses the first sample image and its instruction, then saves the model output under `stage1/results/internvla_n1/`:

```bash
HF_HOME="$PWD/stage1/cache/huggingface" HF_HUB_OFFLINE=1 \
  stage1/envs/internnav-vln/bin/python stage1/scripts/run_internvla_n1_sample_inference.py
```

The upstream sample does not include aligned depth. The runner uses 10 m placeholder depth to allow an inference smoke test; do not report its trajectory as a navigation benchmark result. For valid DualVLN trajectory inference, provide synchronized RGB and depth in meters. The runner accepts `--image`, `--instruction`, `--depth-meters`, `--attention sdpa`, and `--output-dir` overrides; see `--help`.

## Quick start: one config file, one command

This downloads the three code repositories and all model assets listed in the downloader. It creates an isolated downloader environment automatically. It does **not** install the three research environments or execute the benchmark; those have different simulator/dependency requirements, described below.

1. Create a Hugging Face account/token with read access and accept each model's terms in the browser.
2. Copy the config, set your token, and protect the file:

   ```bash
   cp stage1/.env.example stage1/.env
   chmod 600 stage1/.env
   # Edit stage1/.env and replace HF_TOKEN with your read token
   ```

3. Run:

   ```bash
   ./stage1/run_downloads.sh
   ```

4. Download the remaining tools and evaluation data (Miniforge, Habitat-Lab v0.2.4, Isaac Sim 5.0.0, VLN-CE R2R/RxR episodes, Habitat test scenes, and MP3D once licensed). Toggle each step with the `DL_*` variables in stage1/.env; finished steps are skipped on rerun:

   ```bash
   ./stage1/scripts/download_eval_assets.sh
   ```

   Data goes under data/raw/stage1/eval and is symlinked into StreamVLN/data and InternNav/data. Matterport3D requires signing its Terms of Use; set `MP3D_DOWNLOAD_SCRIPT` to the emailed download_mp.py.

Model files go under data/raw/stage1 and code under third_party/stage1. The config is git-ignored. The TIC-VLA release repository can be large, so check disk space first. If access is denied, accept the terms for that exact Hugging Face repository and rerun.

## 0. Machine and account prerequisites

Use Linux x86_64 with an NVIDIA GPU. InternNav's current installation guide lists RTX 4090/A100 and 24 GB system RAM as its inference reference for InternVLA-N1/StreamVLN. This is not a guarantee that every resolution/history setting fits. Checkpoint files, base models, scenes, and episodes may need hundreds of GB of disk.

Record your machine:

```bash
uname -a
nvidia-smi
df -h .
```

You need Git, Python 3 with venv support, Conda/Miniforge for the model environments, and Hugging Face model access. The one-command downloader installs its own Hugging Face CLI environment:

```bash
git --version
python3 --version
conda --version
```

Never place access tokens in committed files.

## 1. Download Stage 1 source repositories

From the project root:

```bash
./stage1/scripts/download_repositories.sh
```

This clones into third_party/stage1/ and leaves existing clones unchanged. Record immutable revisions before experiments:

```bash
git -C third_party/stage1/InternNav rev-parse HEAD
git -C third_party/stage1/StreamVLN rev-parse HEAD
git -C third_party/stage1/TIC-VLA rev-parse HEAD
```

Official repos: [InternNav](https://github.com/InternRobotics/InternNav), [StreamVLN](https://github.com/InternRobotics/StreamVLN), [TIC-VLA](https://github.com/ucla-mobility/TIC-VLA).

## 2. Download model assets

Copy the manifest and review the IDs:

```bash
cp stage1/configs/downloads.env.example stage1/configs/downloads.env
```

The sample manifest includes:

- InternVLA-N1 DualVLN: InternRobotics/InternVLA-N1-DualVLN
- StreamVLN benchmark checkpoint: mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3
- TIC-VLA data/released checkpoint bundle: handsomeYun/TIC-VLA
- TIC-VLA base model: OpenGVLab/InternVL3-1B

After checking terms, disk, and access, run:

```bash
./stage1/scripts/download_checkpoints.sh
```

TIC-VLA's official setup downloads its dataset repository and InternVL3-1B separately. Inspect the downloaded files and set the local paths in that repository's .env.training/.env.testing as its README explains. This script does not fetch Matterport3D/HM3D scene assets or licensed benchmark data. A 401/403 response means the account needs access or terms approval for that exact repository.

## 3. Set up separate model environments

Follow the README at the exact pinned commit if it differs from these current upstream setup notes. Do not install all models in one environment.

### 3A. InternVLA-N1 DualVLN / InternNav

The current InternNav installation guide documents Python 3.10 and PyTorch 2.5.1 with CUDA 11.8 for its model environment:

```bash
conda create -n internnav-vln python=3.10 libxcb=1.14 -y
conda activate internnav-vln
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu118
cd third_party/stage1/InternNav
pip install -e .[model] --no-build-isolation
```

Set checkpoint/config paths according to InternNav's model guide, then run its inference-only demo. Full simulation evaluation requires separately installing the chosen simulator and its dataset. See [official InternNav installation](https://internrobotics.github.io/user_guide/internnav/quick_start/installation.html).

### 3B. StreamVLN

The current StreamVLN README reports Python 3.9, PyTorch 2.1.2, CUDA 12.4, and Habitat-Sim 0.2.4. Its VLN-CE setup uses Habitat-Lab v0.2.4:

```bash
conda create -n streamvln python=3.9 -y
conda activate streamvln
conda install habitat-sim==0.2.4 withbullet headless -c conda-forge -c aihabitat
git clone --branch v0.2.4 https://github.com/facebookresearch/habitat-lab.git third_party/stage1/habitat-lab-v0.2.4
cd third_party/stage1/habitat-lab-v0.2.4
pip install -e habitat-lab
pip install -e habitat-baselines
cd ../StreamVLN
pip install -r requirements.txt
```

The upstream README reports PyTorch 2.1.2 and CUDA 12.4; follow its current install notes and use the [official PyTorch selector](https://pytorch.org/get-started/locally/) to choose a compatible build for your driver/GPU. Its reproduction evaluation also needs VLN-CE episodes and Matterport3D scenes. Start with the released inference/evaluation script; do not download training corpora unless you are reproducing training.

### 3C. TIC-VLA

TIC-VLA's current README documents Isaac Sim 5.0.0, a Conda environment from tic-vla.yaml, and Isaac Sim's own python.sh for DynaNav/testing:

```bash
conda env create -f third_party/stage1/TIC-VLA/tic-vla.yaml
conda activate tic-vla
cd third_party/stage1/TIC-VLA
pip install -e .
```

Install Isaac Sim 5.0.0 using [NVIDIA's official instructions](https://docs.isaacsim.omniverse.nvidia.com/5.0.0/installation/index.html), then configure:

```bash
export ISAAC_SIM_ROOT=/path/to/isaacsim
export ISAAC_SIM_PYTHON="$ISAAC_SIM_ROOT/python.sh"
"$ISAAC_SIM_PYTHON" -c "from isaacsim import SimulationApp; print('Isaac Sim ready')"
```

Set TICVLA_DATA_ROOT, TICVLA_BASE_MODEL_PATH, and checkpoint/output paths in local .env.training/.env.testing files. First run TIC-VLA's official DynaNav example. Keep Isaac Sim runtime dependencies separate from the Conda environment unless the upstream instructions say otherwise.

## 4. Prepare benchmark scenarios

For each upstream smoke test, use its documented small validation split. Original benchmark reproduction requires the exact episode files and scene assets listed in each repository's data instructions. Follow access/license rules.

For the custom G1 comparison, complete stage3 first and fill [benchmark.yaml](configs/benchmark.yaml). Each episode should define:

- Scene ID/revision, split, seed, robot start pose, goal and stop condition.
- Natural-language instruction and required landmark/route order.
- Camera calibration/frame convention, resolution, frame rate, observation history.
- Controller version, safe action bounds, max steps, success radius.
- Held-out perturbations.

Keep original-paper benchmark metrics separate from custom G1 metrics; each model's original preprocessing or metrics may not be fair for cross-model comparison.

## 5. Connect the models to the common G1 runner

The project currently has only a Stage 1 package placeholder in src/g1_vln/stage1_benchmark/. The shared G1 adapters and benchmark runner still need to be implemented, and depend on Stage 3 simulation/logger/scorer.

Give each model an adapter with:

- **Input:** instruction, timestamped RGB frame(s), and only the history/state the model supports, with camera metadata.
- **Output:** raw model response plus a normalized project command (waypoint or bounded vx/vy/yaw-rate), stop/confidence if available, inference time, and conversion/error status.
- **Safety:** validate bounds and send navigation commands to the separate G1 locomotion controller. Do not let a VLN model directly command joint torque by assumption.
- **Log:** image/timestamp reference, raw and normalized action, robot pose before/after, model/checkpoint revision, latency, termination/failure label.

Start with one model and five seeded episodes in one scene. Inspect videos, raw logs, coordinate transforms, control frequency, and scorer output. Then replay the exact episodes with the other models. Expand only after resets and scoring are consistent.

At minimum report success rate, SPL/path efficiency, navigation error, stop accuracy, collisions/falls, timeout rate, and inference latency. Use per-episode paired comparisons and uncertainty where appropriate.

## 6. Save a reproducible run record

For every run save project/upstream git commits, checkpoint repo and revision/file hashes, OS/driver/GPU/CUDA/Python/PyTorch/simulator versions, scenes/episodes/splits/seeds, camera/controller/scorer settings, metrics, logs, and success/failure videos. Use the placeholders in benchmark.yaml as a checklist. Never present planned metrics as measured results.

## Common troubleshooting

- **CUDA/PyTorch import error:** check which model environment is active and match the repo's Python/PyTorch/CUDA profile.
- **Out of memory:** run one model at a time; reduce history/resolution/batch only if supported; separate inference from simulator rendering.
- **Hugging Face access failure:** complete account access and accept terms for that specific repository.
- **Habitat/scene failure:** verify scene assets exist and config points to their root; episode JSON does not include 3D scenes.
- **G1 motion is wrong:** inspect units, coordinate frames, camera/body transform, control frequency, action bounds, and locomotion controller independently.

## Official references

- [InternNav setup](https://internrobotics.github.io/user_guide/internnav/quick_start/installation.html), [InternNav repo](https://github.com/InternRobotics/InternNav), [DualVLN weights](https://huggingface.co/InternRobotics/InternVLA-N1-DualVLN)
- [StreamVLN setup/data](https://github.com/InternRobotics/StreamVLN), [StreamVLN checkpoint](https://huggingface.co/mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3)
- [TIC-VLA setup/DynaNav](https://github.com/ucla-mobility/TIC-VLA), [TIC-VLA data/checkpoint](https://huggingface.co/datasets/handsomeYun/TIC-VLA), [InternVL3-1B base](https://huggingface.co/OpenGVLab/InternVL3-1B)
- [Isaac Sim 5.0.0 installation](https://docs.isaacsim.omniverse.nvidia.com/5.0.0/installation/index.html), [PyTorch install selector](https://pytorch.org/get-started/locally/)
