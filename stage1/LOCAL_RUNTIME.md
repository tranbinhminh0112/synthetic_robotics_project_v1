# Stage 1 local readiness audit

Audit date: 2026-10-04. This records what was actually verified on this workstation. “Model load” means weights were instantiated and moved to the GPU; it does not mean a navigation episode completed.

## Verdict

Stage 1 is **partially set up, not ready for a complete benchmark run**. All three models pass a one-frame inference smoke test (2026-10-04) on the same RGB frame and instruction. None has run a closed-loop episode yet.

| Component | Verified | Remaining blocker |
|---|---|---|
| InternVLA-N1 DualVLN | Full local checkpoint loaded on the RTX PRO 6000 Blackwell (8.38B parameters); a one-frame upstream sample inference returned four right-turn action tokens (`→→→→`) in 1.05 s generation time. The DepthAnythingV2 checkpoint and RGB sample are present. | The sample has no aligned depth; the smoke runner uses 10 m placeholder depth. No valid trajectory score or closed-loop navigation episode has been produced. Habitat dependencies are installed in `internnav-habitat`, but matching benchmark scenes and episode validation remain separate work. |
| StreamVLN | Env `streamvln-blackwell` (PyTorch 2.7.1+cu128) loads all 8.03B parameters. **One-frame inference passed** with `stage1/scripts/run_streamvln_sample_inference.py`: on the InternNav sample frame and instruction it returned `→→→→` (generate 0.54 s, SDPA attention). | No closed-loop episode yet: the R2R `val_unseen` episodes need Matterport3D scans, which are not installed. SDPA does not implement the model's sliding-window attention (warning at load); output looked valid on this frame, but episode behavior is unverified. |
| TIC-VLA | Full 948M-parameter model and checkpoint load. **One-frame inference passed outside Isaac** with `stage1/scripts/run_ticvla_sample_inference.py` (miniforge env `tic-vla`, PyTorch 2.8.0+cu128). On the same sample it produced reasoning text, 3 text waypoints (turn-around heading ≈ −2.0 rad), and 30 action-expert waypoints in 1.84 s. | The DynaNav office sample still segfaults in Isaac Sim RTX SceneDB/rendering plugins before an episode begins, so no closed-loop metrics yet. The VLM samples its output (`do_sample=True`), so text varies with the seed. |
| Shared G1 comparison | — | No common G1 runner/adapters/controller integration is implemented yet (`src/g1_vln/stage1_benchmark/` is a placeholder). |

Matterport3D is intentionally excluded from this readiness target. Its absence blocks only the current StreamVLN R2R sample path. It does not explain the TIC-VLA Isaac Sim crash or replace the missing shared G1 runner.

## GPU and host

The host driver is healthy: NVIDIA driver 595.84 detects the RTX PRO 6000 Blackwell, CUDA tensor work and a FlashAttention bfloat16 kernel passed, and the model-load checks above ran on GPU. The restricted sandbox does not expose `/dev/nvidia*`; GPU commands must run in a normal workstation terminal with device access. A CUDA failure seen only inside that sandbox is not evidence of a broken host driver.

## Existing project assets

- StreamVLN source and Habitat-Lab v0.2.4 source: `third_party/stage1/StreamVLN/`, `third_party/stage1/habitat-lab-v0.2.4/`.
- StreamVLN checkpoint: `data/raw/stage1/streamvln/`.
- R2R/RxR episode files: `data/raw/stage1/eval/datasets/`; R2R `val_unseen` has 1,839 episodes over 11 scans.
- Small Habitat test scenes: `data/raw/stage1/eval/scene_datasets/habitat-test-scenes/`; these are not scenes for those R2R episodes.
- InternVLA-N1 checkpoint/source and required DepthAnythingV2 weights: `third_party/stage1/InternNav/`.
- TIC-VLA base model, release checkpoint, office USD, and Isaac Sim installation are present locally.
- Environments: `stage1/envs/internnav-vln/`, `stage1/envs/streamvln-locked/` (original bundle; GPU-incompatible), and `stage1/envs/streamvln-blackwell/` (upgraded clone).

## StreamVLN environment and sample command

The Blackwell environment is a clone so the original offline bundle remains unchanged. If it needs to be recreated:

```bash
bash stage1/scripts/install_streamvln_offline_env.sh
bash stage1/scripts/setup_streamvln_blackwell_env.sh
```

Then run the sample from a GPU-enabled workstation terminal:

```bash
bash stage1/scripts/run_streamvln_sample_eval.sh
```

The runner expects matching licensed R2R Matterport3D scenes under `data/raw/stage1/eval/scene_datasets/mp3d/`. With those scenes absent it exits before evaluation. Set `STREAMVLN_SAMPLE_SIZE` (default 5), `STREAMVLN_R2R`, `STREAMVLN_MODEL`, and `STREAMVLN_SCENE_ROOT` to override inputs.

InternVLA-N1 environment setup (including fetching its DepthAnythingV2 weight if missing):

```bash
bash stage1/scripts/setup_internnav_project_env.sh
```

The inference smoke command is:

```bash
HF_HOME="$PWD/stage1/cache/huggingface" HF_HUB_OFFLINE=1 \
  stage1/envs/internnav-vln/bin/python stage1/scripts/run_internvla_n1_sample_inference.py
```

It wrote `stage1/results/internvla_n1/last_sample_inference.json`. This proves the VLM action-token path executes; it does not validate navigation because the sample has no depth stream. Use synchronized RGB and depth in meters for the DualVLN trajectory path.

TIC-VLA office sample command, once the Isaac Sim RTX crash is resolved:

```bash
bash stage1/scripts/run_ticvla_office_sample.sh
```

The TIC-VLA script now validates the episode result JSON and returns failure if the simulator exits without clean episode results; a parent process exit code alone is not considered a successful evaluation.
