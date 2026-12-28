# NOTES — quyết định và phát hiện

Nhật ký kỹ thuật của project `vln_g1`. Mỗi mục ghi **quyết định đã chốt** (kèm lý do và phương án đã loại), **phát hiện** khi chạy thật, và **chỗ còn chưa chắc**. Không ghi kế hoạch; kế hoạch nằm trong README của từng stage.

Quy tắc nền của project:

1. Mỗi nhóm công cụ một env riêng, không cài vào conda base.
2. Mọi script nhận `--seed` và một file config YAML, không hard-code đường dẫn.
3. Mọi kết quả ghi kèm commit hash và config đã dùng.
4. Không bịa API hay định dạng dữ liệu; chưa chắc thì đọc source repo và báo lại.
5. Sau mỗi bước, chạy kiểm tra và in bằng chứng rằng cổng đã đạt.
6. Bước nào kẹt lâu thì dừng, mô tả lỗi, đề xuất phương án dự phòng.

---

## 2026-10-07 — Bước 1.0: khung repo và kiểm tra GPU

### Quyết định

**Đ-1.0-a. `vln_g1` chính là thư mục `/home/ubuntu/github/robotics project`, không tạo thư mục con mới.**
Repo này đã chứa checkpoint, 5 conda env và kết quả Phase 1 chạy được. Tách ra một cây `vln_g1/` rỗng bên cạnh sẽ nhân đôi đường dẫn và làm hỏng mọi script đang chạy. Cấu trúc mới được dựng **chồng lên** cây hiện có.
*Hệ quả:* tên thư mục trên đĩa vẫn có dấu cách (`robotics project`). Mọi script phải quote đường dẫn. Đổi tên thư mục là việc riêng, chưa làm.

**Đ-1.0-b. Thêm thư mục còn thiếu, không di chuyển thứ đang chạy.**
Đã tạo: `envs/ layouts/ episodes/ models/ adapters/ benchmark/ results/ docs/`.
Giữ nguyên: `configs/ data/ src/ scripts/ stage1/ third_party/ outputs/ tests/`.
*Chỗ còn vênh so với mô tả ban đầu:*
- `configs/` không có trong danh sách thư mục bạn mô tả, nhưng quy tắc (2) bắt buộc mọi script phải có file YAML. Config dùng chung đặt ở `configs/`, config riêng của stage đặt ở `stage1/configs/` như hiện tại.
- `docs/` (mới) ban đầu tồn tại song song với `documentations/`. Đã gộp, xem Đ-1.0-f.
- `src/g1_vln/` giữ tên package cũ (`g1_vln`) dù project tên `vln_g1`. Xem Đ-1.0-g.

**Đ-1.0-c. Env mới `envs/vln-base`, conda prefix env, Python 3.10.22.**
Không cài gì vào conda base (quy tắc 1). Dùng prefix env (`-p ./envs/vln-base`) thay vì named env để env đi cùng repo, giống 4 env đã có trong `stage1/envs/`.

**Đ-1.0-d. PyTorch `2.11.0+cu128`, không dùng cu130/cu132.**
Trên index của PyTorch hiện có cả `cu128` (torch tới 2.11.0), `cu130` và `cu132` (torch tới 2.14.1). Driver của máy là 595.84 / CUDA 13.2, nên cả ba đều chạy được.
Chọn `cu128` vì: dòng này **đã được chứng minh chạy sm_120 trên đúng máy này** ở env `stage1/envs/internnav-vln` (torch 2.7.1+cu128, DualVLN 8.38B chạy thật với flash-attn 2), và giữ một dòng CUDA duy nhất trong project làm việc chia sẻ wheel biên dịch sẵn (flash-attn, xformers) về sau đỡ rối. `2.11.0` là bản cao nhất của dòng cu128.
*Phương án dự phòng nếu cần kernel Blackwell mới hơn:* cài lại `vln-base` bằng `torch==2.14.1+cu132` (khớp đúng CUDA 13.2 của driver). Đây là env riêng nên đổi không ảnh hưởng env nào khác.

**Đ-1.0-e. Provenance là một module dùng chung, không copy-paste vào từng script.**
`src/g1_vln/common/provenance.py` — `RunContext.open()` tạo `results/<subdir>/<timestamp>/`, ghi sẵn `provenance.json` (commit hash, branch, dirty + danh sách file dirty, seed, toàn bộ config, `sys.argv`, python/env prefix/hostname) và copy **nguyên bytes** file config thành `config.used.yaml`.
Viết bằng cú pháp Python 3.9 và chỉ dùng thư viện chuẩn, để env Habitat (py3.9) import được cùng một module với các env py3.10+.
Khi working tree bẩn, `RunContext` **ghi nhận** chứ không chặn chạy: trạng thái bẩn là một thuộc tính của run cần ghi lại, không phải lý do để không chạy.

### Phát hiện

**P-1.0-a. Trước bước này, quy tắc (3) đang bị vi phạm hoàn toàn.**
Thư mục gốc không phải git repo (`git status` → `fatal: not a git repository`); chỉ 4 repo upstream trong `third_party/` có `.git`. `grep -ril commit stage1/results/` không ra file nào. Nghĩa là run Phase 1 `20261005_183737` (16 case DualVLN) **không ghi được revision của code đã sinh ra nó**. Kết quả đó vẫn dùng được để tham khảo, nhưng không tái lập được theo đúng chuẩn.
*Đã xử lý:* `git init` ở thư mục gốc tại bước này, và mọi script từ nay đi qua `RunContext`. Các script Phase 1 cũ **chưa** được sửa để dùng `RunContext` — việc riêng, chưa làm.

**P-1.0-b. GPU nhìn thấy được từ shell của phiên làm việc này.**
`nvidia-smi` ra RTX PRO 6000 Blackwell, driver 595.84, CUDA 13.2, 97887 MiB, và `/dev/nvidia*` đầy đủ. Khác với ghi chú trong `stage1/LOCAL_RUNTIME.md` (2026-10-04) rằng sandbox không thấy `/dev/nvidia*`. Lưu ý: điều này có thể đổi giữa các phiên; lỗi `CUDA requested but unavailable` cần kiểm tra lại `nvidia-smi` trước khi kết luận driver hỏng.

**P-1.0-c. `torch.cuda.get_device_capability()` ra `(12, 0)`** — đúng sm_120 như kỳ vọng, cổng của bước 1.0 đạt. Số đo matmul xem `results/step1_0_gpu_check/`.

**P-1.0-d. torch cảnh báo `Failed to initialize NumPy` nếu env chưa có numpy.**
Wheel torch không kéo numpy theo. Không phải lỗi, nhưng mọi chuyển đổi tensor↔numpy sẽ chết. Đã thêm `numpy==2.2.6` vào `vln-base`.

**P-1.0-e. GPU là bản Max-Q, không phải bản 600 W.**
`torch.cuda.get_device_properties` trả về `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`, 95.0 GiB, giới hạn công suất 300 W (khớp `nvidia-smi`). Thông lượng bf16 đo được là **302 TFLOP/s** (matmul 4096³, 20 vòng sau 5 vòng warm-up). Con số này là mốc để sau này phát hiện throttling hoặc cài đặt sai, không phải để so với bản 600 W.

**P-1.0-f. `--seed` tái lập đúng.** Chạy `check_gpu.py` hai lần với `--seed 0` ra `mean_abs_output = 51.053043` giống hệt; `--seed 1` ra `51.058647`. Sai số bf16 so với tham chiếu fp32 là `1.41e-03` (ngưỡng trong config là `2e-2`), nên kernel bf16 cho kết quả đúng chứ không chỉ "không văng lỗi".

### Còn chưa chắc / cần chốt

- Có backfill provenance cho các script Phase 1 cũ không, hay chỉ áp dụng từ bước 1.0 trở đi.
- `envs/` ở gốc (mới) và `stage1/envs/` (4 env cũ) đang song song. Chưa di chuyển env cũ vì chúng là conda prefix env, đổi đường dẫn sẽ hỏng shebang và `conda-meta`. Env mới từ nay đặt ở `envs/`.

---

## 2026-10-07 — Chốt ba câu hỏi mở của bước 1.0

**Đ-1.0-f. Gộp `documentations/` vào `docs/`. Một chỗ duy nhất cho tài liệu.**
`git mv` toàn bộ sang `docs/` (giữ lịch sử file), xoá `documentations/`. Cây mới:

```
docs/
├── NOTES.md                              nhật ký quyết định và phát hiện (file này)
├── architecture.md                       ranh giới điều khiển, hợp đồng dữ liệu giữa các stage
├── Robotics_AI_Engineering_Report.docx   bản mô tả 4 stage gốc của project
├── Tran_Binh_Minh_CV_202609.pdf
└── papers/                               InternVLA-N1-DualVLN, StreamVLN, TIC-VLA
```

*Phát hiện kèm theo:* `stage1/README.md` vốn đã trỏ `../docs/architecture.md` và `README.md` vốn đã mô tả `docs/` trong repo map — cả hai là **link hỏng** suốt từ trước vì file thật nằm ở `documentations/`. Gộp xong thì hai chỗ đó tự đúng, không phải sửa text nào.

**Đ-1.0-g. Không đổi tên package `src/g1_vln`.**
Project tên `vln_g1` nhưng package Python giữ `g1_vln`. Đổi tên sẽ phải sửa import trong toàn bộ script Phase 1 đang chạy được và chạy lại kiểm tra, đổi lấy đúng một thứ là tên cho đẹp. Không đáng. **Đây là chênh lệch cố ý, không phải nhầm lẫn** — ai đọc code sau này cần biết `vln_g1` (repo) và `g1_vln` (package) là một.

**Đ-1.0-h. Một chính sách `results/` cho cả repo: track file text, bỏ file nặng.**
Trước đây `stage1/results/*` bị gitignore sạch, nên run Phase 1 `20261005_183737` nằm ngoài git hoàn toàn. Giờ cả `results/` lẫn `stage1/results/` đều track `json/jsonl/md/txt/yaml` và bỏ `png/jpg/jpeg/mp4/npy/npz/pt`.
Lý do: quy tắc (3) đòi mọi **số liệu** truy ngược được về commit, mà số liệu nằm trong file text. Ảnh overlay và ảnh debug là bằng chứng để người xem, tái tạo được bằng cách chạy lại, và là thứ làm phình repo.
*Đã thêm vào git:* 104 KB gồm `report.md`, `summary.json`, `results.jsonl` và 16 file `llm_output_*.txt` của Phase 1, cộng 3 file `last_sample_inference.json`. 16 overlay PNG và 26 ảnh JPG debug ở lại trên đĩa.
*Lưu ý giới hạn:* commit mà các file này được thêm vào **không phải** commit đã sinh ra chúng — run đó chạy khi repo chưa có git. Chúng được track để không mất, không phải để coi là đã có provenance. Đây chính là lý do tồn tại của Đ-1.0-e.

---

## 2026-10-07 — Bước 1.1: policy đi bộ cho G1 (mjlab)

### Quyết định

**Đ-1.1-a. Dùng mjlab trực tiếp, không dùng `unitree_rl_mjlab`.**
Cả hai đều có task velocity tracking cho G1. Chọn mjlab vì repo đang hoạt động (commit mới nhất 2026-10-05, `bd37751b`) và task `Mjlab-Velocity-Flat-Unitree-G1` nằm sẵn trong đó. `unitree_rl_mjlab` (commit `1425b15f`, 2026-04-13) được giữ lại trong `third_party/locomotion/` làm tham chiếu cho sim2real và biến thể 23-DOF.
*Lưu ý tên task:* kết quả tìm kiếm web nói task tên `Unitree-G1-Flat` — đó là tên của `unitree_rl_mjlab`. Tên thật trong mjlab là `Mjlab-Velocity-Flat-Unitree-G1`, đọc từ `src/mjlab/tasks/velocity/config/g1/__init__.py`.

**Đ-1.1-b. Env `envs/mjlab` sync bằng chính `uv.lock` của repo.**
`uv sync --locked --extra cu130 --python 3.13`, với `UV_PROJECT_ENVIRONMENT` trỏ vào `envs/`. Dùng `--locked` để bộ phụ thuộc đúng bằng bộ mà CI của mjlab test. 170 gói, 6.5 GB. `uv` cài dạng binary độc lập vào `~/.local/bin`, không đụng conda base.

**Đ-1.1-c. `logger=tensorboard`, không dùng WandB.**
`RslRlBaseRunnerCfg.logger` mặc định là `"wandb"`. Phải truyền `--agent.logger tensorboard` nếu không nó sẽ đòi đăng nhập WandB.

**Đ-1.1-d. `scripts/play_g1.py` tự lái command thay vì dùng `play` của mjlab.**
`mjlab.scripts.play` chỉ mở viewer tương tác và lấy lệnh ngẫu nhiên, không chạy được kịch bản cố định. Script tự viết vô hiệu hoá `rel_standing_envs`, `rel_heading_envs`, `rel_world_envs`, `rel_forward_envs` và đẩy `resampling_time_range` lên 1e9. Khi đó `_resample_command` không bao giờ nổ và `_resolve_command` thành no-op, nên giá trị ghi vào `vel_command_b` **trước** `step()` sống sót tới observation.
Cơ sở: trong `ManagerBasedRlEnv.step()` thứ tự là physics → terminations → rewards → reset → `forward()` → `command_manager.compute()` → obs. Policy phản ứng với lệnh trễ đúng một control step (20 ms).

### Phát hiện

**P-1.1-a. Không có lỗi tương thích Blackwell nào.**
Warp 1.14.0 khởi tạo trên `sm_120` với mempool, CUDA Toolkit 12.9 / Driver 13.2. Cảnh báo duy nhất là `torch.jit.script is deprecated`. Khác hẳn TIC-VLA/Isaac Sim ở Stage 1 vẫn segfault ở RTX renderer.

**P-1.1-b. Tốc độ train.** 4096 env, 0.41–0.43 s/iteration, **229 000 env-steps/s**. Phân rã: collection 0.373 s (87%), learning 0.056 s (13%) → nghẽn ở mô phỏng vật lý, không phải ở PPO. VRAM chỉ dùng 2.4 / 97.9 GB, nên tăng VRAM không giúp gì; muốn nhanh hơn phải tăng `num_envs`.

**P-1.1-c. Cổng đầu tiên tôi viết sai, và nó đã cho qua một policy đứng yên.**
Cổng chỉ kiểm tra "không ngã". Checkpoint iteration 500 đứng im tuyệt đối (lệnh 0.5 m/s → đo −0.00 m/s) và cổng báo PASSED. Đã thêm `tracks_linear_command`, `tracks_angular_command`, `actually_walked` (path ≥ 7 m). Đối chứng âm giữ ở `results/step1_1_play_g1/20261007_170357` (path 0.34 m, trượt cả ba).
*Bài học áp dụng cho mọi cổng sau:* một cổng chỉ kiểm tra "không xảy ra điều xấu" luôn được thoả bởi hành vi không làm gì cả.

**P-1.1-d. Policy không xoay được tại chỗ. Có ngưỡng rõ rệt ở `vx ≈ 0.3 m/s`.**
Đo bằng `configs/play_g1_turn_sweep.yaml` trên checkpoint 4200 (`results/step1_1_turn_sweep/`):

| lệnh vx | lệnh wz | wz đạt | sai số |
|---|---|---|---|
| 0.0 | 0.3 | 0.01 | 0.286 |
| 0.0 | 0.5 | 0.02 | 0.483 |
| 0.1 | 0.5 | 0.07 | 0.430 |
| 0.2 | 0.5 | 0.08 | 0.417 |
| **0.3** | 0.5 | **0.46** | 0.073 |
| 0.5 | 0.5 | 0.50 | 0.039 |

Dưới 0.3 m/s robot gần như không quay; từ 0.3 m/s trở lên bám vận tốc góc gần hoàn hảo. Không cải thiện giữa iteration 2900 (0.07) và 4100 (0.06), nên **đây không phải thiếu train**.
*Nguyên nhân nghi ngờ (chưa xác minh bằng thực nghiệm):* phân phối lệnh lúc train hiếm khi có `vx ≈ 0` kèm `|wz|` lớn. `velocity_env_cfg.py` lấy mẫu `lin_vel_x`, `lin_vel_y` đều trong `(-1, 1)` nên xác suất cả hai cùng gần 0 chỉ khoảng 1%, cộng thêm `rel_standing_envs=0.1` dạy robot "đứng yên" khi lệnh bằng 0.
*Hệ quả cho Stage 1:* adapter phải hiện thực lệnh "rẽ trái/phải" của StreamVLN bằng **cung tròn ở ≥ 0.3 m/s**, không phải xoay tại chỗ. Đây là ràng buộc thật lên thiết kế adapter, không phải chi tiết kỹ thuật bỏ qua được.

### Trạng thái cổng Bước 1.1

Theo **cổng bạn đặt** ("đi hết chuỗi lệnh không ngã"): **đạt** — robot chạy hết 1600 bước của cả 5 phase, `max tilt 3.5°`, không termination nào nổ.
Theo **kiểm tra chặt hơn tôi thêm vào**: trượt ở `tracks_angular_command` vì phase `turn_in_place` (lệnh `wz=0.5` ở `vx=0`). Nguyên nhân là P-1.1-d, không phải lỗi train.

---

## 2026-10-07 — Bước 1.2: scene văn phòng và G1 trong scene

### Quyết định

**Đ-1.2-a. Dựng scene trong mjlab, không dùng MuJoCo thuần.** (quyết định bạn yêu cầu chốt trước)
Chạy policy trong đúng stack đã train giữ nguyên ba thứ mà MuJoCo thuần sẽ phải khớp bằng tay: bố cục observation (111 chiều cho critic, 160 cho actor của bản tracking), thứ tự 29 khớp, và hệ số PD cùng `scale`/`offset` của `JointPositionAction`. Sai một trong ba thì policy vẫn chạy và vẫn ra số, chỉ là sai — đúng loại lỗi khó phát hiện nhất.

**Đ-1.2-b. Office là một `EntityCfg` dạng Fixed Non-articulated.**
Docstring của `mjlab.entity.Entity` liệt kê sẵn tổ hợp **"Fixed Non-articulated | Table, wall"**, nên tường/bàn/tủ là use case có hỗ trợ, không phải hack. Cách làm theo đúng mẫu của asset G1: `EntityCfg(spec_fn=lambda: mujoco.MjSpec.from_file(office.xml))`. Scene `attach` nó với prefix `office/`.
*Hai phương án đã loại:* (1) `terrain_type` — chỉ nhận `"generator"` hoặc `"plane"`, không nhận MJCF tuỳ ý; (2) `SceneCfg.spec_fn` — hook sửa `MjSpec` trước khi compile, chạy được nhưng đi vòng qua lớp Entity nên mất `scene["office"]` và các tiện ích đi kèm.

**Đ-1.2-c. Office MJCF không có sàn.** Terrain `plane` của scene đã cung cấp sàn; thêm một plane nữa sẽ chồng mặt và gây z-fighting.

**Đ-1.2-d. Phải bỏ event `randomize_terrain`.**
`play=True` của mjlab thêm event này. Với office cố định đặt ở gốc toạ độ, nó sẽ dịch mặt đất ra khỏi layout.

**Đ-1.2-e. `njmax` 300 → 3000, `nconmax` → 6000.**
Task phẳng đặt `njmax=300` cho mặt phẳng trống. Office thêm 22–31 geom tường và nội thất.

**Đ-1.2-f. Lái bằng waypoint follower tỉ lệ, không phải chuỗi lệnh mở.**
Bộ điều khiển đọc tư thế từ sim, tính sai số hướng tới waypoint, xuất `(vx, wz)`. Đây đúng là giao diện mà model VLN sẽ lái về sau, nên phần này dùng lại được cho adapter.

### Phát hiện

**P-1.2-a. Cổng bằng số cho qua một video rỗng.**
Lần chạy đầu: mọi kiểm tra PASS, nhưng video là **một mảng xám phẳng**. Camera mặc định của task velocity là `distance=3.0, elevation=-5.0, azimuth=90.0` — tức cách robot 3 m về bên cạnh, gần ngang tầm mắt. Trong hành lang rộng 2 m với tường cao 2.5 m, chỗ đó nằm **bên trong tường**.
Đã thêm `video_shows_scene` (độ lệch chuẩn pixel).

**P-1.2-b. Kiểm tra "ảnh không phẳng" vẫn chưa đủ.**
Sau khi nâng camera lên `elevation=-50°`, ảnh hiện office rất rõ, `video_shows_scene` PASS với std 50 — nhưng **vẫn không thấy robot**, vì tường bên cao 2.5 m che mất ở góc đó. Điều kiện hình học: tia nhìn phải vượt tường cao 2.5 m ở khoảng cách ngang 1 m, tức `tan(e) > (2.5 − 0.78)/1.0`, nên `e > 60°`. Đặt `elevation=-68°`.
Đã thêm `robot_visible_to_camera`: dựng vị trí camera từ `(distance, azimuth, elevation)` rồi test cắt đoạn thẳng camera→robot với từng hộp tường bằng phương pháp slab. Đây là kiểm tra hình học, không phải heuristic trên pixel.
*Bài học:* "ảnh có nội dung" và "ảnh có thứ cần xem" là hai điều kiện khác nhau. Cổng nào nói "trong video" thì phải kiểm tra được cả hai.

**P-1.2-c. Phòng ban đầu dồn về một đầu hành lang.** Thuật toán xếp phòng chạy từ một đầu, nên hành lang dài hơn nhu cầu sẽ để lại đuôi trống (6 m trên 17 m ở seed 0). Đã sửa bằng cách rải phần dư vào các khoảng cách giữa các phòng trên mỗi bên.

---

## 2026-10-07 — Bước 1.3: camera egocentric RGB-D

### Thông số hiện tại (chưa chốt — Bước 1.6 sẽ chỉnh theo từng model)

Tất cả nằm trong [configs/camera_g1.yaml](../configs/camera_g1.yaml); script không hard-code số nào.

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| Tên camera | `head_rgbd` | trong model đã compile là `robot/head_rgbd` |
| Body gắn | `torso_link` | **G1 của mjlab không có body `head`** |
| Offset trong body | `(0.10, 0.0, 0.33)` m | x tới trước, y sang trái, z lên |
| **Chiều cao đo được** | **1.140 – 1.148 m** | đo từ `cam_xpos` lúc robot đang đi, không phải số cấu hình |
| Pitch | 0° | dương là cúi xuống |
| FOV | **90° dọc** → 106.3° ngang | xem ghi chú bên dưới |
| Độ phân giải | 640 × 480 | |
| Far clipping plane | 225.0 m | pixel ở đúng giá trị này là "không có tín hiệu" |

**Về FOV:** `fovy` của MuJoCo là **góc nhìn dọc**. 90° dọc trên khung 4:3 tương đương **106.3° ngang** — rộng hơn nhiều so với **79° ngang** mà DualVLN được huấn luyện (Phase 1, `vln_r2r.yaml`). Config có trường `fov_axis` để không bao giờ phải đoán đang nói về trục nào. Đây là chênh lệch cần xử lý ở Bước 1.6.

### Quyết định

**Đ-1.3-a. Camera thêm qua `EntityCfg.cameras` của mjlab, không sửa XML của G1.**
`CameraCfg(name, body, mode, fovy, pos, quat)` là spec editor có sẵn. Giữ nguyên asset gốc của mjlab.

**Đ-1.3-b. Quaternion camera dựng bằng `mujoco.mju_mat2Quat`, không quy đổi tay.**
Camera MuJoCo nhìn theo **−z** của chính nó, **+y** là hướng lên. Để nhìn theo +x của body: `x_cam = right`, `y_cam = up`, `z_cam = −forward`. Script dựng ma trận rồi để mujoco đổi sang quaternion.

**Đ-1.3-c. Đối chiếu depth bằng `mujoco.mj_ray`, không bằng ray-cast tự viết.** Xem P-1.3-c.

**Đ-1.3-d. Thêm đèn vào layout MJCF.** Xem P-1.3-d.

### Phát hiện

**P-1.3-a. G1 của mjlab không có body `head`.**
Chuỗi động học kết thúc ở `torso_link` (29 body, không có head/neck). G1 thật mang RealSense D435i trên đầu, nên đây là **offset từ thân**, không phải gắn đầu thật. Camera do đó nghiêng theo độ ngả của thân: đo được pitch của camera dao động **+3.1° đến +3.8°** (ngửa lên) khi robot đang đi. Cần nhớ khi so với dữ liệu huấn luyện của model VLN, vốn giả định camera gắn cố định theo chiều ngang.

**P-1.3-b. Camera attach bị thêm prefix tên.**
`Scene.attach()` đặt tiền tố `robot/` nên `mujoco.Renderer.update_scene(camera="head_rgbd")` báo *The camera "head_rgbd" does not exist*. Script tự dò `robot/<name>` trước rồi mới tới `<name>`.

**P-1.3-c. Ray-cast tự viết trên danh sách hộp của layout là sai công cụ.**
Phiên bản đầu đối chiếu depth tâm ảnh với ray-cast tự viết trên `labels.json`. 8/10 frame khớp tới 0.002 m, nhưng 2 frame lệch tới 1.06 m. Nguyên nhân: tia **lọt qua khe cửa** vào trong phòng, nơi có nội thất và tường mà bản thân phép chiếu vẫn thấy — nhưng điều quan trọng hơn là danh sách hộp **không hề chứa** sàn (terrain plane) lẫn chính thân robot.
Đã thay bằng `mujoco.mj_ray` trên model đã compile. Nó thấy đúng những gì renderer thấy và còn **trả về tên geom bị chạm** (`office/corridor_end_end`, `office/corridor_wall_left_2`, …). Sai số còn lại tối đa 0.26 m, tập trung ở các frame tia chạm tường ở góc rất xiên — ở đó lệch dưới một pixel cũng dịch điểm va chạm đi khá xa. Ray-cast cũ vẫn được ghi lại trong report làm đối chiếu độc lập, nhưng **không dùng để quyết cổng**.

**P-1.3-d. Đèn chiếu thẳng xuống gần như không làm sáng tường đứng.**
Ảnh egocentric đầu tiên có tường gần như đen. Thêm 8 đèn trần chiếu thẳng xuống **không cải thiện gì**: tia sáng gặp tường đứng ở góc tới sát 90° nên thành phần khuếch tán gần bằng 0. Đã đổi sang đèn chiếu **xiên** (`dir = 0, ±0.45, −0.89`, luân phiên trái/phải) cộng 2 đèn `directional` lấp bóng. Tường, khung cửa và mặt sàn giờ phân biệt rõ.
Lý do phải sửa trước Bước 1.4: model VLN không thể gọi tên một landmark mà nó không nhìn thấy, và đổi layout sau khi đóng băng tập test sẽ làm hỏng hash.

**P-1.3-e. Scene không có trần.** Phía trên khung ảnh là nền đen (bầu trời), chiếm **15–30 %** số pixel và đều là "không có tín hiệu" ở mặt phẳng cắt xa. Cảm biến RGB-D thật cũng không trả về gì khi nhìn trời, nên về mặt dữ liệu là hợp lý, **nhưng** văn phòng thật có trần và model VLN huấn luyện trên quét Matterport luôn thấy trần. Đây là một khoảng cách miền (domain gap) đã biết. Chưa thêm trần vì nó sẽ chặn camera nhìn từ trên xuống dùng cho video của Bước 1.2. Cần quyết ở Bước 1.6.

**P-1.3-f. Cổng ban đầu hiểu sai "không có tín hiệu" thành "giá trị sai".**
Phiên bản đầu đòi **mọi** pixel nằm trong [0.05, 40] m, nên trượt vì 15.6 % pixel ở đúng 225.0077 m. Đó là mặt phẳng cắt xa, đọc trực tiếp từ `model.vis.map.zfar * model.stat.extent`. Đã tách: `valid_depth_fraction` chỉ tính trên các pixel **có** trả về khoảng cách, cộng thêm `no_return_fraction` có ngưỡng riêng. Depth PNG 16-bit dùng 0 để đánh dấu không có tín hiệu, theo quy ước thông thường.

**P-1.3-g. `np.bool_` làm `json.dumps` chết, và thông báo lỗi gây hiểu nhầm.**
So sánh giữa `np.float64` và `float` trả về `np.bool_`; `json` từ chối và báo *Object of type bool is not JSON serializable* — đọc như thể `bool` của Python không serialize được. Đã sửa ở gốc: `RunContext.write_json` dùng `default=_json_default`, xử lý numpy scalar, numpy array và `Path`.

---

## 2026-10-07 — Bước 1.4: episode và tập test đóng băng

### Hash của tập test

```
episodes/manifest_test.jsonl
sha256 = 84ab947eaf56d077e615e38df48484561fe1764f857b9cfc2cd983bf798023b0
10 episode, 2 layout test (office_seed2, office_seed3), mỗi layout 5
```

> **Hash này là bản nháp, chưa phải bản đóng băng cuối.** Instruction hiện vẫn là
> câu sinh tự động. Sau khi sửa tay trong `episodes/instructions_test.yaml` và chạy
> `episodes/generate_episodes.py --freeze`, hash sẽ đổi và **phải ghi lại ở đây**.

`episodes/manifest_train.jsonl`: 18 episode (office_seed0 8/10, office_seed1 10/10),
sha256 `f82016d8a01a5e9c...`. Tập train **không** đóng băng.

### Quyết định

**Đ-1.4-a. Occupancy grid dựng từ **model đã compile**, không parse XML bằng tay.**
`mujoco.MjModel.from_xml_path()` rồi đọc `geom_type`, `geom_pos`, `geom_size`. Nhờ vậy lưới không thể lệch khỏi thứ mà simulator thật sự nạp. Đây là áp dụng trực tiếp bài học P-1.3-c.
Độ phân giải 0.05 m; chướng ngại nở thêm **0.35 m** (G1 rộng ~0.30 m ở thân, cộng biên an toàn), nên đường A* tìm được là đường robot đi lọt thật.

**Đ-1.4-b. A* 8 hướng với heuristic octile, chặn cắt góc chéo.**
Octile là khoảng cách đúng cho lưới 8 hướng nên heuristic vẫn admissible (A* ra đường tối ưu thật). Bước chéo bị từ chối nếu một trong hai ô kề bị chặn, nếu không đường đi sẽ "lách" qua khe chéo giữa hai bức tường mà robot không qua được.

**Đ-1.4-c. Loại cặp start/goal gần như đường thẳng bằng `tortuosity ≥ 1.15`.**
`tortuosity = độ dài A* / khoảng cách đường chim bay`. Cặp có tỷ số ~1.0 chỉ kiểm tra khả năng giữ hướng, không kiểm tra điều hướng. 10 episode test có tortuosity **1.19 – 1.97**.

**Đ-1.4-d. Instruction nằm ở file riêng `episodes/instructions_test.yaml`.**
Sửa tay trực tiếp trong JSONL vừa khó đọc vừa dễ làm hỏng hash. File YAML này là **nguồn sự thật** cho instruction: một khi tồn tại, generator đọc nó thay vì sinh lại template, nên chỉnh sửa tay không bị ghi đè. Episode nào bị sửa sẽ được đánh dấu `instruction_source: hand_edited`.

**Đ-1.4-e. Chia theo layout, không chia theo episode.** `office_seed0`, `office_seed1` là train; `office_seed2`, `office_seed3` là test. Chia theo episode trong cùng một layout sẽ rò rỉ hình học sang tập test. Tập validation để trống có chủ ý.

### Phát hiện

**P-1.4-a. `office_seed0` chỉ sinh được 8/10 episode train.**
Bộ sinh yêu cầu mỗi episode có một đích **khác nhau** (phòng hoặc vật thể), và seed0 chỉ có 4 phòng + 11 vật thể, trong đó nhiều vật thể không thoả điều kiện độ dài 5–15 m hoặc tortuosity. Không phải lỗi — là hệ quả của ràng buộc. Nếu cần nhiều episode hơn thì phải nới điều kiện đích duy nhất hoặc sinh thêm layout.

**P-1.4-b. Template đầu tiên sinh câu lặp "Walk from the corridor along the corridor".**
Đã sửa: xuất phát từ hành lang thì dùng *"Walk along the corridor, then …"*, xuất phát từ trong phòng thì *"Leave the X, follow the corridor, then …"*. Dù sao đây cũng chỉ là bản nháp để sửa tay.

**P-1.4-c. `verify_manifest.py` đã được kiểm chứng bằng đối chứng âm.**
Sửa đúng một chữ trong instruction của một bản sao manifest → hash đổi từ `84ab947e…` sang `1d0b8a43…`, script báo `FROZEN TEST SET: MISMATCH` và thoát mã 1. Nếu chỉ kiểm tra trên file nguyên vẹn thì không biết được nó có thật sự bắt lỗi hay không.

---

## 2026-10-07 — Bước 1.5: InternNav và InternVLA-N1

### Trạng thái: đạt cổng, **không mất 6 tiếng** vì hạ tầng đã có sẵn

Bước này đặt giờ chốt 6 tiếng. Thực tế gần như toàn bộ tiền đề đã dựng từ công việc trước (Phase 1, 2026-10-05), nên phần việc còn lại chỉ là xác minh lại và viết tài liệu I/O.

| Tiền đề | Trạng thái | Ghi chú |
|---|---|---|
| Env `stage1/envs/internnav-vln` | ✅ đã có | py 3.10.21, torch 2.7.1+cu128, transformers 4.51.0 |
| flash-attn | ✅ **2.8.3 chạy được trên sm_120** | không cần hạ cấp, không cần SDPA thay thế |
| Checkpoint InternVLA-N1-DualVLN | ✅ đã có | 16 GB, `data/raw/stage1/internvla_n1_dualvln` |
| Code InternNav | ✅ đã có | `7a5c6240`, không sửa dòng nào |
| Demo inference | ✅ chạy lại hôm nay | run `stage1/results/phase1_internvla_n1/20261007_181844` |

**Về tương thích Blackwell:** không gặp trở ngại nào ở bước này. flash-attn 2.8.3 nạp và chạy bình thường trên sm_120 với torch 2.7.1+cu128. Không phải dùng attention mặc định của PyTorch. (Khác với TIC-VLA/Isaac Sim vẫn segfault — xem `stage1/LOCAL_RUNTIME.md`.)

### Bằng chứng cổng — demo ra action thật

Run 3 case, greedy, flash-attention-2:

| Case | Output S2 | Kiểu | Kết quả |
|---|---|---|---|
| `a00_table` | `↓` | pixel_goal | pixel goal `(u=281, v=180)` → S1 ra quỹ đạo |
| `a01_tv` | `←←←←` | discrete | 4 action `LEFT` |
| `v01_door` | `←←←←` | discrete | 4 action `LEFT` |

Latency: S2 trung bình **0.44 s** (p95 0.99 s), S1 trung bình **0.16 s**.
Độ dài quỹ đạo trung bình 2.98 m. Tất cả quỹ đạo hữu hạn.

**Tái xác nhận diễn giải pixel goal:** `heading_error_deg_median = 1.62°` so với **16.23°** nếu đảo trục. Khớp với kết quả Phase 1 (1.9° / 16.7°) trên bộ 16 case lớn hơn.

### Tài liệu

[docs/internvla_io.md](internvla_io.md) — hợp đồng vào/ra đầy đủ, mọi con số kèm file và số dòng của source. Gồm cả mục **"Chưa chắc chắn"** với 8 điểm chưa xác minh được.

### Phát hiện

**P-1.5-a. Model có ba kiểu output, không phải một.**
Một lần gọi có thể trả về (1) chuỗi action rời rạc, (2) yêu cầu cúi camera `↓`, hoặc (3) toạ độ pixel dẫn tới quỹ đạo của S1. Adapter **bắt buộc** xử lý cả ba. Coi `↓` là lệnh di chuyển thì robot sẽ không bao giờ tới đích.

**P-1.5-b. Đơn vị depth không được kiểm tra ở bất kỳ đâu.**
Nhánh Habitat chia depth cho 1000 (nguồn là PNG 16-bit milimet), agent realworld thì không chia. Đưa sai đơn vị vào sẽ **không báo lỗi**, chỉ cho quỹ đạo sai. MuJoCo của ta trả mét nên đưa thẳng được, nhưng phải xử lý giá trị "không có tín hiệu" ở mặt phẳng cắt xa (P-1.3-f).

**P-1.5-c. Lịch sử frame là lấy mẫu trải đều, không phải cửa sổ trượt.**
`np.linspace(0, episode_idx-1, 8)` — frame đầu episode **luôn** có mặt, các mốc giữa thưa dần khi episode dài ra. Adapter nào tự nuôi lịch sử kiểu "8 frame gần nhất" là đã lệch khỏi phân phối train.

**P-1.5-d. `plan_step_gap` không có giá trị mặc định ở đâu trong repo.**
Chỉ được đọc từ `args` tại `internvla_n1_agent_realworld.py:47`; grep toàn repo không ra chỗ nào đặt. Người gọi bắt buộc tự chọn, và chưa biết giá trị nào khớp với lúc huấn luyện. Đây là tham số điều khiển nhịp gọi S2, ảnh hưởng trực tiếp tới latency closed-loop.

**P-1.5-e. `max_new_tokens` mâu thuẫn giữa hai chỗ:** 128 ở agent realworld, 1024 ở config evaluator.

**P-1.5-f. Khoảng cách camera giữa model và scene của ta đã lượng hoá được.**
FOV ngang **79° (model) so với 106.3° (của ta)**; chiều cao **1.25 m so với 1.14 m**; model có look-down 30°, ta **chưa có**; camera của ta nghiêng theo thân ±3.8°, dữ liệu train thì camera cố định so với mặt phẳng ngang. Toàn bộ là việc của Bước 1.6.

**P-1.5-g. Giới hạn vận tốc của upstream khớp dải train của policy ta, nhưng có một mâu thuẫn.**
`trajectory_tovw` kẹp `linear_vel` vào `[0, 0.5]` m/s và `angular_vel` vào `[-0.5, 0.5]` rad/s — đúng dải lệnh policy đi bộ của ta quen. **Nhưng** hàm này có thể trả `linear_vel ≈ 0` kèm `angular_vel` lớn, mà P-1.1-d đã đo được là policy của ta **không xoay khi `vx < 0.3 m/s`**. Adapter phải xử lý, nếu không robot sẽ đứng im trong lúc model tưởng nó đang quay.

---

## 2026-10-07 — Bước 1.6: StreamVLN và model thứ ba

### Kết luận chính: suy luận của StreamVLN **tách được hoàn toàn** khỏi Habitat

Ba bằng chứng độc lập, chi tiết ở [streamvln_io.md](streamvln_io.md) mục 1:
1. `streamvln_agent.py` không import habitat ở bất kỳ dòng nào; habitat chỉ nằm trong 5 file đánh giá/thu thập dữ liệu.
2. Repo có sẵn `http_realworld_server.py` — đường chạy chính thức cho robot thật, gọi đúng `VLNEvaluator.step()`.
3. `step()` **tự làm giả** depth và pose, kèm comment của upstream: *"Currently the model does not use voxel pooling. So we only use the rgb"*.

**Hệ quả:** StreamVLN **chỉ dùng RGB**. Camera depth ở Bước 1.3 không cần cho model này.

### Quyết định

**Đ-1.6-a. Cài flash-attn 2.8.3 cho `streamvln-blackwell`.**
Trước đó env chỉ có SDPA và transformers cảnh báo nguyên văn: *"Sliding Window Attention is enabled but not implemented for `sdpa`; unexpected results may be encountered"* (`config.json` đặt `sliding_window = 131072`). Wheel `cp39` `cxx11abiTRUE` cho torch 2.7 cài được, kernel bf16 chạy trên sm_120. Sau khi cài, cảnh báo biến mất và output giữ nguyên `→→→→` trên frame thử. Trên một frame thì SDPA và FA2 cho cùng kết quả, nhưng trên episode dài có KV cache thì chưa kiểm chứng — dùng FA2 để khỏi phải tranh luận.

**Đ-1.6-b. Model thứ ba là TIC-VLA** (bạn chọn). Repo và checkpoint **đều công khai và đã tải sẵn**; lỗi segfault trước đây nằm ở Isaac Sim RTX renderer, mà ta dùng mjlab nên không chạm tới. Xác nhận lại hôm nay bằng `run_ticvla_sample_inference.py`. Phương án thay thế đã xác minh là có thật (NaVILA RSS'25, Uni-NaVid RSS'25) nhưng không dùng tới.

### Phát hiện

**P-1.6-a. Ngữ nghĩa hành động rời rạc của hai model trùng nhau**, và do **chính prompt phát biểu**: StreamVLN ghi thẳng *"TURN LEFT (←) or TURN RIGHT (→) by 15 degrees, MOVE FORWARD (↑) by 25 centimeters"*. InternVLA dùng cùng con số. Nên phần chuyển action rời rạc → lệnh vận tốc dùng chung được.

**P-1.6-b. StreamVLN dùng KV cache, InternVLA thì không.** StreamVLN giữ `past_key_values` giữa các bước và reset bộ nhớ mỗi `num_frames=32` bước. InternVLA có biến `past_key_values` nhưng **bị comment out** khi gọi `generate`. Hệ quả: StreamVLN **phải** được cấp mọi frame, InternVLA thì không.

**P-1.6-c. Một phép `replace` thừa trong StreamVLN.** Dòng 199 thay chuỗi `' Where should you go next to stay on track?'` vốn **không tồn tại** trong prompt của nó (tàn dư copy từ InternVLA). Vô hại nhưng gây nhầm khi đọc code.

**P-1.6-d. Sinh hỏng bị quy thành STOP.** `if len(action_seq) == 0: action_seq = [0]`. Phải phân biệt "model quyết định dừng" với "không parse được" ở Bước 1.9.

---

## 2026-10-07 — Bước 1.7: adapter cho từng model

### Quyết định kiến trúc

**Đ-1.7-a. Policy server: model chạy sau socket, simulator là client.**
Ba model ở ba env không tương thích (StreamVLN py3.9, InternNav py3.10, TIC-VLA miniforge) còn simulator cần py3.13 + torch 2.14. **Không thể chung tiến trình.** Cả hai upstream đều đã có server HTTP cho đúng lý do này (`http_internvla_server.py`, `http_realworld_server.py`).
Phân chia: **server trả output thô của model; việc đổi sang lệnh vận tốc nằm ở phía simulator**, vì chỉ bên đó mới biết tư thế robot. Giao thức `adapters/protocol.py` dùng thư viện chuẩn và cú pháp py3.9 nên import được ở mọi env.

**Đ-1.7-b. Camera chỉnh theo VLN-CE cho cả ba model:** 640×480, **hfov 79°** (= fovy 63,45°), cao **1,25 m** (offset z 0,33 → 0,44), cộng camera thứ hai cúi 30° cho InternVLA. Cả InternVLA lẫn StreamVLN đều huấn luyện trên VLN-CE; TIC-VLA không công bố camera nên dùng chung — ba model trên ba camera khác nhau thì không so sánh được.

**Đ-1.7-c. Lịch sử do adapter tự giữ, không ép một đối tượng lịch sử chung.**
Mỗi model xử lý lịch sử một kiểu (InternVLA dựng lại prompt từ linspace; StreamVLN giữ KV cache, reset mỗi 32 bước). Ép chung sẽ đẩy ít nhất một model ra ngoài phân phối train.

**Đ-1.7-d. Nhịp gọi khác nhau theo thiết kế từng model**, đặt bằng `call_every`:
`streamvln: 1` (cần mọi frame cho KV cache), `internvla: 50` (1 s), `ticvla: 75` (1,5 s).
Lý do: TIC-VLA tốn ~2 s mỗi lần suy luận và kế hoạch trải 9 s; gọi mỗi 4 bước (0,08 s) sẽ mất **25 phút cho một episode 60 giây**.

### Phát hiện — đây là bước lắm lỗi nhất, đúng như bạn cảnh báo

**P-1.7-a. `pose_range` ghi sau khi env đã dựng thì không có tác dụng.**
Event manager giữ **bản sao riêng** của term config. Ghi vào `env_cfg.events[...]` sau khi `ManagerBasedRlEnv` tồn tại là **im lặng không làm gì**, và mọi episode xuất phát ở gốc toạ độ thay vì điểm start. Phải ghi qua `env.event_manager.get_term_cfg("reset_base")`. Đã thêm kiểm tra: nếu robot sinh ra cách điểm start quá 0,25 m thì **báo lỗi dừng ngay**.

**P-1.7-b. Ngưỡng khởi phát dáng đi là 0,40 m/s, không phải 0,30.**
P-1.1-d đo được policy không xoay dưới ~0,3 m/s. Nhưng đó là lúc **đang đi**. Đo lại từ **trạng thái đứng yên** (`configs/play_g1_gait_onset.yaml`), kèm lệnh quay `wz = -0.4`:

| lệnh vx | vx đạt | wz đạt |
|---|---|---|
| 0.20 | −0.00 | −0.02 |
| 0.30 | 0.06 | −0.16 |
| **0.40** | **0.28** | **−0.32** |
| 0.50 | 0.40 | −0.32 |

Nên adapter dùng **hai mức**: 0,45 m/s khi đang đứng, 0,30 m/s khi đã đi (`moving_speed_threshold = 0.20`).

**P-1.7-c. Bộ điều khiển tỉ lệ đơn giản có một "dải chết" chí mạng.**
Phiên bản đầu bóp `vx` theo `facing = 1 − |err|/0.35` rồi chỉ nâng sàn khi `|err| > 0.35`. Ở `|err| ≈ 0.34` nó phát lệnh `vx = 0.01, wz = -0.51` → robot **đứng im 6 giây**, vì dưới ngưỡng khởi phát thì không có cả tịnh tiến lẫn quay. Sửa: **mọi bước còn quãng đường đều chạy ít nhất bằng sàn**.

**P-1.7-d. Bám waypoint rời rạc là sai thuật toán cho robot này.**
Bán kính quay tối thiểu là `turn_min_vx / max_yaw_rate`. Với dung sai waypoint 0,30 m nhỏ hơn bán kính 0,5 m, robot **lượn vòng quanh waypoint mãi mãi** — quan sát thật: dừng ở 0,35 m so với dung sai 0,30 m. Đã thay bằng **pure pursuit** trên đường gấp khúc: mục tiêu luôn cách phía trước một đoạn cố định dọc đường đi, nên không phải là thứ robot cần "chạm".

**P-1.7-e. Lookahead quá dài thì cắt góc và đâm vào khung cửa.**
Với lookahead 1,2 m, oracle kẹt ở **đúng cửa ra vào** trong 4/5 episode (cách tâm cửa 0,33–0,72 m). Giảm còn **0,8 m** → oracle đạt **5/5**, NE 0,65–0,80 m. Cửa rộng 1 m với bán kính quay 0,5 m là sát giới hạn, và lookahead là tham số quyết định.

**P-1.7-f. TIC-VLA: dò chữ "stop" trong văn bản là sai.**
Adapter đầu tiên dừng ở **bước 0 của mọi episode** vì chính instruction chứa chữ "stop" ("… and stop inside it"). Thay bằng: dừng khi **kế hoạch không đi đâu** (`max |(x,y)| < 0.25 m`) trong **3 lần lập kế hoạch liên tiếp**.

**P-1.7-g. TIC-VLA có hai nguồn waypoint lệch nhau hai bậc độ lớn.** Waypoint văn bản trong `<answer>` so với tensor action-expert `[1,30,2]`. Dùng waypoint văn bản vì đó là nguồn duy nhất có hợp đồng được prompt phát biểu rõ. Xem [ticvla_io.md](ticvla_io.md).

**P-1.7-h. Checkpoint locomotion phải được ghim, và chọn trên tập train.**
`find_latest_checkpoint` lấy bản mới nhất, mà train vẫn đang chạy — nên **mỗi model trong cùng một lần chạy lại dùng một policy đi bộ khác nhau**. Tệ hơn: khả năng đi lọt cửa **không đơn điệu theo iteration** — oracle đạt 5/5 với checkpoint ~19k nhưng chỉ 1/3 với checkpoint 22750. Đã thêm `locomotion_checkpoint` vào config. Việc chọn checkpoint **phải dùng `manifest_train.jsonl`** (layout seed0/seed1); chọn trên tập test là rò rỉ.

---

## 2026-10-07 — Bước 1.8: benchmark và chỉ số

### Kết quả

Tập test đóng băng, 10 episode, 2 layout giữ riêng. Cùng một checkpoint locomotion cho mọi dòng (`model_12500.pt`, chọn trên tập train).

| policy | SR | SPL | NE (m) | va chạm/ep | ngã | bước | inference (s) |
|---|---|---|---|---|---|---|---|
| **oracle** | **100%** | 1.000 | 0.75 | 0.6 | 0% | 1697 | – |
| internvla | 0% | 0.000 | 6.71 | 1.3 | 0% | 1148 | 0.507 |
| streamvln | 0% | 0.000 | 5.07 | 1.8 | 0% | 794 | 0.101 |
| ticvla | 0% | 0.000 | 5.64 | 1.1 | 0% | 1336 | 2.037 |

**Oracle đạt 100% và SPL 1.000** — mốc trên chạm trần. Nghĩa là tầng đi bộ, bộ điều khiển, layout, episode và định nghĩa chỉ số đều hoạt động, nên **mọi thiếu hụt của model là chuyện điều hướng, không phải chuyện đi bộ**. Đây chính là giá trị của baseline này.

Không model nào thành công episode nào. Với n = 10 thì khoảng tin cậy rất rộng, nhưng khoảng cách tới oracle là 100 điểm phần trăm nên kết luận "cả ba đều chưa điều hướng được trong cấu hình này" là vững; còn **xếp hạng giữa ba model thì chưa** — NE 5.07 so với 6.71 m nằm trong khoảng tin cậy chồng nhau.

### Quyết định

**Đ-1.8-a. Thành công đòi hỏi model **chủ động báo dừng** trong bán kính 2 m.** Hết bước trong khi đang đứng ngay trên đích **không** tính là thành công: instruction chưa được hoàn thành. Đây là lựa chọn có hệ quả — nó phân biệt "đi đúng chỗ" với "biết mình đã tới".

**Đ-1.8-b. Va chạm là một **proxy**, và được ghi rõ là proxy.** Đếm tiếp xúc thật bị nhiễu bởi bàn chân luôn chạm sàn mỗi bước. Thay vào đó đếm số **lần đi vào** vùng cách tường/nội thất dưới 0.25 m.

**Đ-1.8-c. Checkpoint locomotion chọn trên tập train** (`benchmark/select_locomotion.py`), với tiêu chí `(SR, SPL, −va chạm, −NE)`. Va chạm được ưu tiên hơn NE vì trong nhóm cùng SR 100% thì NE chênh nhau 3 cm (nhiễu) còn va chạm chênh 5 lần.

### Phát hiện

**P-1.8-a. Train lâu hơn làm policy đi bộ TỆ ĐI, và dao động mạnh.**
Quét oracle trên tập train qua 10 checkpoint:

| iteration | 2500 | 5000 | 7500 | 10000 | 12500 | 15000 | 17500 | 20000 | 22500 | 23450 |
|---|---|---|---|---|---|---|---|---|---|---|
| SR | 100% | 100% | 100% | 100% | **100%** | 83% | 67% | **17%** | 33% | 100% |

Không đơn điệu chút nào. Lấy bản cuối cùng là một lựa chọn tồi và có thể rơi đúng vào vùng hỏng. Đây cũng là lý do train đã được dừng ở 25533 thay vì chạy đủ 30000.

**P-1.8-b. Trần số bước phải được kiểm chứng bằng oracle.**
Rút `max_steps` từ 3000 xuống 2000 cho nhanh khiến **hai episode của oracle chạm trần khi chỉ còn cách đích 0.82 m và 1.24 m** — SR của mốc trên tụt từ 100% xuống 80% vì đúng một dòng config. Nếu không có oracle thì hai thất bại giả đó đã bị ghi vào kết quả như một đặc tính của model.

**P-1.8-c. Server mồ côi làm hỏng số liệu trong im lặng.**
Server InternVLA mới không bind được cổng (`Errno 98 Address already in use`) vì còn một server cũ từ lần chạy bị kill. Client gọi `/health`, **server cũ trả lời hợp lệ**, nên 6 episode đã chạy trên cấu hình cũ (`plan_step_gap=4` thay vì 50) mà không có dấu hiệu gì. Chỉ lộ ra khi server cũ chết giữa chừng.
Đã vá: server sinh **token ngẫu nhiên**, client bắt buộc kiểm tra khớp. Sáu kết quả hỏng đã xoá và chạy lại.

**P-1.8-d. Chi phí chạy: nghẽn khác nhau theo policy.**

| num_envs | ms/bước | ms mỗi env-bước |
|---|---|---|
| 1 | 9.47 | 9.474 |
| 5 | 9.81 | 1.962 |
| 10 | 11.00 | **1.100** |
| 20 | 11.27 | 0.564 |

Mô phỏng 1 environment là **latency-bound**, không phải GPU-bound: train chạy 4096 env ở 4.4 µs mỗi env-bước, tức tốt hơn **2100 lần** trên mỗi env. `njmax` không ảnh hưởng (đã đo). mjlab đã dùng CUDA graph capture nên không phải chi phí khởi chạy kernel.
Nhưng với **ba model thì nghẽn là inference, không phải mô phỏng** (StreamVLN: 11 phút inference trên tổng 13). Nên:
- oracle → gộp env (`num_envs`), lợi 8.6×
- model → **chia shard**, mỗi shard một bản model riêng; VRAM 98 GB đủ cho 4 bản StreamVLN hoặc 8 bản TIC-VLA. Đã thêm `--shard/--num-shards/--port-offset`.

**P-1.8-e. Camera video phải cấu hình trước khi dựng env.** `OffscreenRenderer` dựng `MjvCamera` trong hàm khởi tạo, nên sửa config sau đó không có tác dụng và video ra mặt trong của tường — đúng lỗi P-1.2-a lặp lại ở chỗ khác.

---

## 2026-10-07 — Bước 1.9: phân loại lỗi

| policy | high_collision | off_route | stuck | wrong_stop | error | success |
|---|---|---|---|---|---|---|
| oracle | 0 | 0 | 0 | 0 | 0 | **10** |
| internvla | 1 | 0 | 6 | 3 | 0 | 0 |
| streamvln | 2 | 1 | 4 | 3 | 0 | 0 |
| ticvla | 0 | 0 | 9 | 0 | 1 | 0 |

Năm nhãn quyết định được từ log, theo thứ tự ưu tiên vật lý trước (ngã → kẹt → va chạm nhiều → lệch tuyến → dừng sai → hết giờ).

**Hai nhãn không thể tự động**: *không hiểu instruction* và *nhận thức sai*. Không dữ liệu đo nào quyết định được chúng — phải xem video. `results/failure_labels.csv` đã sinh sẵn một dòng cho mỗi thất bại, nhãn tự động đã điền, hai cột đó để trống cho người điền.

**Quan sát sơ bộ (chưa phải kết luận):**
- **TIC-VLA kẹt 9/10** — gần như không bao giờ đi tới nơi. Nó cũng là model duy nhất không có token STOP, nên tín hiệu dừng phải suy ra từ kế hoạch.
- **InternVLA kẹt 6/10, dừng sai 3/10.** Dừng sai ở NE 8.8 m là model **chủ động** báo đã tới trong khi còn cách đích gần 9 m.
- **StreamVLN phân bố đều hơn**: 4 kẹt, 3 dừng sai, 2 va chạm nhiều, 1 lệch tuyến. Nó cũng đi ít bước nhất (794) — dừng sớm nhất.

---

## 2026-10-07/08 — Bước 1.10: policy đi bộ xoay tại chỗ

**Đ-1.10-a.** Task mới `VlnG1-Velocity-Flat-Unitree-G1-Spin` (`src/g1_vln/stage1_benchmark/spin_task.py`): ~25% env nhận lệnh xoay tại chỗ (đo được 27.2%, |ωz| trung bình 0.40, không bị ghi đè sau 50 bước).
**Đ-1.10-b.** Tiêu chí là "xoay mà không trôi", không phải "bám đúng tốc độ góc": adapter đóng vòng theo yaw đo được. Trôi mỗi 15°: 0.006–0.015 m ở vx=0, so với 0.157 m khi xoay bằng cung tròn ở vx=0.5.
**Đ-1.10-c.** Tách `turn_vx_discrete` (lệnh xoay của model) khỏi `turn_min_vx = 0.30` (bộ bám đường). Ở 0.00 và 0.15, oracle không hội tụ trong 0.9 m cuối.
**P-1.10-a.** Checkpoint lại không đơn điệu: iter 5000 SR 100% trên train, iter 7999 chỉ 17%. Ghim `model_5000.pt`.
**P-1.10-b.** `select_locomotion.py` hard-code `experiment_name="g1_velocity"`, nên đã quét nhầm checkpoint của policy cũ. Giờ tên experiment được đọc từ `rl_cfg` của task.

## 2026-10-08 — Bước 1.11: tập test 41 episode, sửa adapter/chỉ số, lượt chạy chính thức

Tập test mới: 6 layout (seed 2–7) × 7 = 41 episode (seed4 chỉ có 6), `sha256 56f5973c…`. Layout 0–7 giữ nguyên từng byte khi sinh thêm.

**P-1.11-a. TIC-VLA lệch với driver vòng lặp đóng của upstream** (`DynaNav/behavior/spot_test_ticvla.py`). Lái theo action-expert `waypoints[0]` (l.1435), không theo waypoint văn bản; 4 ảnh cách 3 s (l.1317); `previous_waypoints_text` là dịch chuyển THẬT mỗi 1 s theo định dạng train (l.820-840, 1369) — adapter cũ nhét lại chính kế hoạch của model; `robot_type="legged robot"` (l.1053). Trước sửa: 10/10 stuck.
**P-1.11-b. Sentinel `(-100,-100)` của TIC-VLA** = "còn < 9 s quỹ đạo" (`ticvla/data/vlm_data.py` l.519-528), không phải "đã tới". Dùng thẳng làm STOP thì dừng sớm 3–5 m. Giờ: dừng khi sentinel VÀ action-expert < 0.30 m, 2 lần liên tiếp.
**P-1.11-c. SPL bị kẹp ở 1.0.** A* 8 hướng phình 0.35 m dài hơn đường ngắn nhất 4–10%. Giờ dùng `geodesic_length_m` (any-angle, phình 0.25 m = ngưỡng va chạm). Oracle: quãng đi + NE khớp geodesic trong ~2%.
**P-1.11-d. n=10 không xếp hạng được model.** Mở rộng lên 41. Đích vật thể chỉ chọn khi loại vật là duy nhất trong phòng; mỗi đích tối đa 2 lần (quy tắc cũ kẹt vĩnh viễn khi một ứng viên không khả thi).
**P-1.11-e. InternVLA xoay vòng tại chỗ.** Gọi lại mỗi 1 s cắt lệnh xoay 60° còn ~15°; model thấy cùng cảnh nên xoay tiếp (`←←←←` lặp lại trong log). Thêm `wait_for_discrete`: chỉ gọi khi hàng đợi rỗng và đã qua `call_every`; `wants_frame` dùng cùng điều kiện.
**P-1.11-f. Robot không xoay phải được khi đứng yên** (spin check: phải 24.6° so với trái 63.5°), adapter chờ mãi. `turn_vx_discrete: 0.1` (trôi 0.023 m/15°) và `turn_timeout_steps: 200`.
**P-1.11-g. Bộ phát hiện kẹt v2 dùng hiệu số yaw**, nên trái 60° rồi phải 60° bị tính là đứng yên. v3 cộng dồn |Δyaw| mỗi 10 bước (0.2 s) để lọc dao động dáng đi.
**P-1.11-h. OOM do nhồi GPU 96/98 GB:** StreamVLN (KV cache tăng dần) ghi ra episode `error` giả. VRAM đo được: InternVLA ~21 GB, StreamVLN ~18 GB+, TIC-VLA 5→27 GB, sim ~1.7 GB. Thêm `--skip-done`; luôn xoá kết quả `error` trước khi tổng hợp.
**P-1.11-i. Câu hỏi mở:** InternVLA kết thúc < 1 m từ điểm xuất phát trong 17/41 episode (oracle 0, StreamVLN 5); pixel goal thường sát mép dưới ảnh cúi. Chưa phân biệt được hành vi model hay lỗi quy đổi pixel → quỹ đạo S1. Đề xuất kiểm chứng trên R2R val_unseen (Habitat, dữ liệu có sẵn ở `stage2/Matterport3D/`).

| policy | SR | NE (m) | va chạm/ep | ngã |
|---|---|---|---|---|
| oracle | 98% [93,100] | 0.76 | 1.1 | 0% |
| internvla | 2% [0,7] | 5.88 | 1.0 | 0% |
| streamvln | 5% [0,12] | 5.10 | 2.3 | 0% |
| ticvla | 0% | 4.84 | 2.4 | 0% |

Báo cáo đầy đủ: [stage1_report.html](stage1_report.html).

## 2026-10-08 — Stage 2: thông luồng trên dữ liệu thật

**P-2.0-a.** ViPE build hỏng vì conda kéo `cuda-nvcc` 13.4 (CCCL 3 bỏ `thrust::get`). Ghim `cuda-nvcc=12.8`.
**P-2.0-b.** Đường dẫn repo có dấu cách làm cờ của torch extension bị tách. Env thật đặt ở `~/.local/share/vln_g1_envs/vipe`, `envs/vipe` là symlink; build qua symlink repo `/home/ubuntu/github/robotics_project`.
**P-2.0-c.** `qc_pose` so RPE trong hệ camera MuJoCo (y lên, nhìn −z) với ViPE (OpenCV, y xuống, nhìn +z). Sau khi đổi trục: RPE xoay 3.83° → 0.11°, ATE 1.8 cm (không đổi).
**P-2.0-d.** `record_clips.py` chỉ giữ 5 s đầu mỗi episode; giờ cắt cả episode thành các clip 121 frame liên tiếp.
**P-2.0-e.** Cosmos 3 Nano qua vLLM-Omni, 1 clip 121 frame: 480p/50 bước/depth ~9 phút (khi chia GPU), 480p/25 bước 3.7 phút, 256p 1 phút, 480p/3 control 13.7 phút. Server tự cắt request sau 600 s (`VLLM_OMNI_VIDEO_SYNC_TIMEOUT`).
**P-2.0-f.** Qwen relabel: strict OOV loại 2/2 câu tốt vì từ thường; mở rộng allowlist và cấm từ chỉ màu sắc/vật liệu (sẽ đổi sau khi Cosmos render). Self-test 7/7, 2/2 câu thật được chấp nhận. Instruction viết theo episode, không theo clip 5 s.

## 2026-10-08 — Format study: thông luồng R0–R3 đầu-cuối (thin)

Lệnh: `fmt_study/run_full.sh --tag thin` (3 route, 100 bước LoRA, 10 episode eval). Mọi bước tự chạy: route → Qwen viết câu (tự bật/tắt server) → R1 render → G1 đi trong replica → R2 → Cosmos depth 256p (tự bật/tắt server) → ViPE + QC pose → R3 → route chung → 3 LoRA → eval R0–R3 × (gốc, xáo câu) → bảng. Thư mục: `data/fmt_study/runs/thin/`, bảng ở `eval/summary.md`.

| | gốc SR | xáo câu SR | NE gốc (m) |
|---|---|---|---|
| R0 base | 0.70 | 0.20 | 2.42 |
| R1 scan | 0.70 | 0.20 | 2.67 |
| R2 replica | 0.80 | 0.10 | 2.64 |
| R3 replica+Cosmos | 0.80 | 0.30 | 2.74 |

Chỉ 1 route chung để train (2 câu) và 10 episode eval: chênh lệch là 1 episode, **không kết luận được gì**. Đây là bằng chứng luồng chạy, chưa phải kết quả nghiên cứu. Xáo câu làm SR rơi 0.5–0.7 ở mọi điều kiện: StreamVLN dùng câu lệnh thật.

**P-F.4-a. Gộp LoRA vào trọng số bf16 làm mất gần hết cập nhật.** Delta LoRA nhỏ hơn bước lượng tử bf16 của trọng số: sau khi merge chỉ ~1% phần tử đổi, cosine với delta thật 0.16. Eval phải gắn adapter không merge: `fmt_study/eval_lora.py` (bọc `streamvln_eval.eval()`), gọi qua `LORA=<ckpt> scripts/run_streamvln_eval_mp3d.sh`.
**P-F.4-b.** Evaluator upstream luôn lỗi ở `all_gather` cuối khi chạy 1 tiến trình; mọi dòng episode đã ghi trước đó. Tiêu chí hoàn tất là số dòng `result.json`, không phải exit code.
**P-F.4-c.** Bug bash trong orchestrator: `local c=${1%%:*} out=$D/${c}` mở rộng `$c` trước khi gán, nên lấy biến vòng lặp ngoài; cả 8 lượt eval ghi vào một thư mục. Đã tách lệnh và chạy lại; lần chạy hỏng đã bị xoá.
**P-F.4-d. Ghi G1 không tất định.** Cùng seed, cùng replica: r002 lần 1 ra 6 clip / 14% pose lệch (bị loại), lần 2 ra 7 clip / 5% (giữ). Tập route giữ lại của R2 thay đổi giữa các lần chạy.
**P-F.4-e. QC scale của ViPE trên Cosmos 256p** loại 2/15 clip có ATE chỉ 4–10 mm nhưng scale 0.68–0.75 (ngưỡng [0.75, 1.33], giữ từ Stage 2). Có thể là ViPE ước lượng sai thang trên video 320×256 chứ không phải hình học hỏng. Chưa đổi ngưỡng.
**P-F.4-f. Sức chứa của nhà zsNo4HB9uLZ:** cách 1 m khỏi 200 đầu/cuối test, hai phòng khác nhau: separation 2.0 m → 5 route, 1.0 m → 9, 0.5 m → 16 (`configs/fmt_study/routes_dense.yaml`). Muốn hơn ~16 route phải train trên nhiều nhà (replica theo từng scene, chưa làm).
**P-F.4-g.** Replica hiện tại đã có tường vòng ngoài + trần (build 19:45). Còn hở tường sát đồ (khoảng đen phía trên tủ TV ở R2); Cosmos tự vẽ tường ở R3. Cosmos 256p ra 320×256 (5:4), resize về 640×480 nên méo ngang ~6%.
**Thời gian (thin, 3 route):** Qwen ~1 phút, record 1.5 phút, Cosmos ~50 s/clip, ViPE ~1 phút/clip (lần đầu thêm ~2 phút load), train ~2.5 phút/LoRA/100 bước, eval 10 episode ~3–4 phút/lượt (~21 GB/lượt; 4 lượt song song vừa).

## 2026-10-09 — Format study: lượt uplift3 và lỗi nhãn hành động

**uplift3** (16 route, Cosmos 25 bước, không ViPE QC, 300 bước LoRA lr 1e-5, 1 seed, eval 300 episode): R0 0.583; R1 0.543 (−4.0, CI [−8.0, −0.3]); R2 0.550 (−3.3, [−8.3, +1.3]); R3 0.520 (−6.3, [−11.3, −1.3]). Mọi format đều kém R0.
**P-F.5-a.** ViPE trên video gốc MuJoCo cũng ra scale 0.78–0.82 ở đúng các clip Cosmos bị loại → nới `scale_range` QC thành [0.5, 2.0].
**P-F.5-b.** Chọn route R2/R3: không tính 2 pose đầu (warmup 1 s, G1 đã đi ~0.4 m) và 4 pose cuối (G1 dừng trong `goal_tol_m` 0.8 m) vào tỉ lệ vi phạm. 5/16 → 10/16 route giữ lại.
**P-F.5-c. LỖI NHÃN (nguyên nhân chính nghi ngờ của việc SR giảm).** Loader upstream đọc `actions[1:] + [0]` (vln_action_dataset.py:743), tức là chờ `[-1, a_0, …]` không có STOP cuối (như streamvln_trajectory_generation.py). Renderer của ta ghi `[a_0, …, 0]` → mọi nhãn lệch sớm 1 bước, STOP sớm 1 bước, 21/60 frame của r000 sai nhãn. Sửa: `render_habitat_paths.to_upstream`, và `common_routes.upstream_actions` tự đổi dữ liệu cũ. Mọi LoRA trước ngày này (thin, uplift3) đều train trên nhãn lệch.
**P-F.5-d.** Bootstrap CI giờ lấy mẫu theo quỹ đạo (100 quỹ đạo × 3 câu lệnh), không theo episode.
**P-F.5-e.** `stage2/Matterport3D/mp3d/mp3d_habitat.zip` (15 GB nén, 22 GB, 90 nhà) chưa giải nén; mới có 2 nhà ở `data/mp3d/scene_datasets/mp3d/`.
