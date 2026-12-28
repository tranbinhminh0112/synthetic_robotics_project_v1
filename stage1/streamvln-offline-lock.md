# StreamVLN offline setup lock

Lock basis: upstream StreamVLN requirements at commit `e48f6ff7e9201d93aae003e8f64b04c00cec13bc`; Habitat-Lab tag `v0.2.4`, local commit `1639e1ae732ba1e84199a1a04b79c7243c3f8586`.

## Pinned runtime

| Component | Pin |
|---|---|
| OS/architecture | Linux x86_64; use the same Ubuntu/glibc family on the download/build host and server |
| Python | 3.9 (upstream); this server env currently has 3.9.23 |
| Habitat-Sim | 0.2.4, Conda package with `withbullet headless`, channels `conda-forge`, `aihabitat` |
| Habitat-Lab | v0.2.4, editable install of `habitat-lab` and `habitat-baselines` |
| PyTorch | 2.1.2; pair with torchvision 0.16.2. Upstream README reports CUDA 12.4; requirements pin CUDA 12.1 runtime wheels. Select the CUDA wheel build explicitly and keep the NVIDIA driver on the server host. |
| Transformers | 4.45.1 |
| Decord | 0.6.0 |
| PEFT | 0.5.0 |
| Full Python dependencies | Exact pins in `../third_party/stage1/StreamVLN/requirements.txt` at the commit above |
| Model | Existing checkpoint folder `../data/raw/stage1/streamvln/` |
| R2R/RxR episodes | Existing `../data/raw/stage1/eval/datasets/`; MP3D skipped for now |

The current server's existing `streamvln` env is **not this lock**: Python 3.9.23, torch 2.7.1+cu128, torchvision 0.22.1+cu128, and missing transformers/decord/peft/torch-scatter/deepspeed. Build a clean `streamvln-locked` env rather than incrementally changing the old one.

## Recreate on a machine with internet

Run from the project root, using Linux x86_64. Keep the same files and versions for the server install:

```bash
conda create -n streamvln-locked python=3.9.23 pip -y
conda activate streamvln-locked
conda install habitat-sim=0.2.4 withbullet headless -c conda-forge -c aihabitat -y
```

Clone/checkout the pinned repositories and install Habitat-Lab:

```bash
git clone https://github.com/InternRobotics/StreamVLN.git third_party/stage1/StreamVLN-pinned
git -C third_party/stage1/StreamVLN-pinned checkout e48f6ff7e9201d93aae003e8f64b04c00cec13bc
git clone --branch v0.2.4 https://github.com/facebookresearch/habitat-lab.git third_party/stage1/habitat-lab-v0.2.4
cd third_party/stage1/habitat-lab-v0.2.4
pip install -e habitat-lab
pip install -e habitat-baselines
cd ../../..
```

Install PyTorch 2.1.2 / torchvision 0.16.2 using the official CUDA wheel index chosen for the target driver, then install the exact StreamVLN requirements. Do not let the second command silently upgrade/downgrade the selected torch pair; stop and resolve any conflict:

```bash
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r third_party/stage1/StreamVLN-pinned/requirements.txt
```

`torch-scatter==2.1.2` has compiled wheels tied to Python, PyTorch and CUDA. If pip cannot find a matching wheel, use the matching PyG wheel index for `torch-2.1.2+cu121` rather than compiling an arbitrary version. `deepspeed` and Git-based requirements can also need compiler/build dependencies, so prepare them on matching Linux x86_64, not Windows/macOS.

## Prepare a transferable offline bundle

The safest portable artifact is a **wheelhouse and Conda package cache**, not a copied live Conda directory. On the internet-connected preparation computer:

1. Match Linux x86_64, Python 3.9, and preferably the server's Ubuntu release/glibc. Use the commands above to create the env and resolve the same pins.
2. Download the StreamVLN Hugging Face model checkpoint and R2R/RxR archives only if they are not already on the server. For this workspace they are already present; skip re-downloading them.
3. Save the Conda package cache after installing Python/Habitat-Sim, and save all Python wheels/build artifacts. VCS requirements (`clip`, `depth-camera-filtering`) must be fetched at their pinned commits; ensure their built wheels/sources are in the bundle.
4. For PyG, include the wheel matching torch 2.1.2 + CUDA 12.1 + CPython 3.9 + Linux x86_64. Keep any generated `deepspeed` wheel if the install builds one.
5. Copy the bundle to the server, then create/install from local caches. Keep the lock files and a manifest with SHA-256 checksums beside the bundle.

Conda/pip do not provide one universally reliable command to produce a complete offline bundle from this mixed editable/VCS/compiled dependency set. Build it on a matching Linux machine and capture the resolved package list; don't assume a Windows laptop's wheel downloads will install on Linux.

## GPU visibility is separate from the lock

The NVIDIA driver belongs to the server OS and must not be copied into this environment. At the latest check, this session's `streamvln` env reported `torch.version.cuda=12.8`, `torch.cuda.is_available()=False`, and `device_count=0`; an earlier check in this session reported CUDA available. That inconsistent visibility does not establish whether the physical server driver is healthy. On the server, run `nvidia-smi` and check GPU visibility from the exact `streamvln-locked` Python process. If other workloads use GPU on the same server, compare whether they run in a container/service that passes through `/dev/nvidia*` while this process does not.
