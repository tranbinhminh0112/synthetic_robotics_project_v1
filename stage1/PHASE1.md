# Phase 1 — InternVLA-N1 DualVLN chạy dual-system trên RGB-D thật

> **Mục tiêu:** chứng minh InternVLA-N1 DualVLN chạy **đủ luồng dual-system** trên máy này (S2 → look-down → pixel goal → S1 → trajectory) với ảnh RGB-D thật, kèm kiểm tra hình học và hình ảnh để xác nhận output hợp lý.
>
> **Trạng thái (2026-10-05):** ✅ hoàn thành. Run tham chiếu: `stage1/results/phase1_internvla_n1/20261005_183737/`.
>
> **Phạm vi:** mỗi case là **một quyết định** của model, robot **chưa di chuyển**. Chạy closed-loop và đo SR/SPL là việc của Phase 2.

Mục lục: [1. Chạy nhanh](#1-chạy-nhanh) · [2. Tổng quan luồng](#2-tổng-quan-luồng) · [3. Bản đồ code](#3-bản-đồ-code) · [4. Bước 1: render viewpoint](#4-bước-1--render-viewpoint-habitat) · [5. Case và instruction](#5-case-và-instruction) · [6. Bước 2: quyết định của DualVLN](#6-bước-2--một-quyết-định-của-dualvln) · [7. Kiểm tra hình học](#7-kiểm-tra-hình-học) · [8. Output](#8-output) · [9. Kết quả hiện tại](#9-kết-quả-run-tham-chiếu) · [10. Mở rộng](#10-thêm-case-hoặc-scene) · [11. Xử lý sự cố](#11-xử-lý-sự-cố) · [12. Giới hạn và bước tiếp theo](#12-giới-hạn-và-bước-tiếp-theo)

---

## 1. Chạy nhanh

Chạy từ thư mục gốc project, trong terminal có quyền truy cập GPU:

```bash
bash stage1/scripts/run_phase1.sh                              # render (nếu chưa có) + chạy cả 16 case
bash stage1/scripts/run_phase1.sh --only a00_table v01_bed     # chỉ chạy vài case
PHASE1_RERENDER=1 bash stage1/scripts/run_phase1.sh            # bắt buộc render lại
```

Thời gian: render khoảng 1 phút, model load khoảng 5 s, mỗi case khoảng 0.3–0.5 s. Kết quả nằm ở `stage1/results/phase1_internvla_n1/<YYYYmmdd_HHMMSS>/`. Nên mở `report.md` và `overlays/` trước.

**Điều kiện cần có** (đều đã sẵn trên máy này):

| Thành phần | Đường dẫn |
|---|---|
| Env Habitat (py3.9, habitat-sim 0.2.4) | `stage1/envs/internnav-habitat` |
| Env model (py3.10, torch 2.7.1+cu128, flash-attn) | `stage1/envs/internnav-vln` |
| Checkpoint DualVLN | `data/raw/stage1/internvla_n1_dualvln/` |
| Code InternNav (commit `7a5c624`) | `third_party/stage1/InternNav/` |
| Habitat test scenes (`.glb` và `.navmesh`) | `data/raw/stage1/eval/scene_datasets/habitat-test-scenes/` |

Không cần Matterport3D và không cần mạng (`HF_HUB_OFFLINE=1`).

---

## 2. Tổng quan luồng

```
┌────────────────────── env: internnav-habitat ──────────────────────┐
│ phase1_render_frames.py                                            │
│   habitat-test-scenes (.glb + navmesh)                             │
│     → chọn viewpoint "thoáng" (median depth lớn, ít vật cản gần)   │
│     → render 2 view: nhìn thẳng (pitch 0°) + nhìn xuống (30°)      │
│     → data/processed/stage1/phase1_frames/<frame>/                 │
│          rgb.png  depth.npy  rgb_down.png  depth_down.npy  meta.json│
└───────────────────────────────┬────────────────────────────────────┘
                                │  file trên đĩa (không cần chung env)
┌───────────────────────────────▼──────── env: internnav-vln ─────────┐
│ phase1_run_internvla_n1.py   + stage1/configs/phase1_cases.yaml     │
│   với mỗi case (viewpoint + instruction):                           │
│                                                                     │
│   [S2] frame nhìn thẳng, resize 384×384 ──► text                    │
│        ├── "←←←←" / "→→→→" / "↑…" ──► outcome = discrete            │
│        ├── "STOP"                  ──► outcome = stop               │
│        └── "↓" (xin cúi camera)                                     │
│              │                                                      │
│   [S2] frame nhìn xuống 640×480, nối tiếp hội thoại ──► "a b"       │
│              │   pixel goal: u = a (cột), v = b (hàng)               │
│              ▼                                                      │
│   [S1] latent của pixel goal + RGB 224² + depth 224² (≤ 5 m)        │
│        ──► N trajectory mẫu ──► trung bình = plan (x tiến, y trái)  │
│              │                                                      │
│   [Analyse] chiếu ngược pixel goal ra mặt sàn, so với điểm cuối plan│
│   [Overlay] ảnh thẳng | ảnh cúi + goal + plan | top-down            │
│   ──► results.jsonl · summary.json · report.md · overlays/*.png     │
└─────────────────────────────────────────────────────────────────────┘
```

Tách thành hai bước chạy trong **hai env khác nhau** vì Habitat-Sim 0.2.4 chỉ có trên py3.9, còn model cần py3.10 với torch cu128 cho GPU Blackwell. Hai bước giao tiếp với nhau **chỉ qua file**.

---

## 3. Bản đồ code

| File | Vai trò | Env |
|---|---|---|
| [stage1/scripts/run_phase1.sh](scripts/run_phase1.sh) | Chạy lần lượt bước 1 và bước 2, mỗi bước với đúng Python của nó | shell |
| [stage1/scripts/phase1_render_frames.py](scripts/phase1_render_frames.py) | Bước 1: chọn viewpoint và render RGB-D | `internnav-habitat` |
| [stage1/scripts/phase1_run_internvla_n1.py](scripts/phase1_run_internvla_n1.py) | Bước 2: CLI chạy case, ghi kết quả | `internnav-vln` |
| [stage1/configs/phase1_cases.yaml](configs/phase1_cases.yaml) | Danh sách case (viewpoint + instruction) | — |
| [src/g1_vln/common/camera.py](../src/g1_vln/common/camera.py) | `PinholeCamera`: intrinsic, phép chiếu body ↔ pixel, quy ước hệ trục. Chỉ dùng numpy, py3.9+ | cả hai |
| [src/g1_vln/stage1_benchmark/internvla_n1.py](../src/g1_vln/stage1_benchmark/internvla_n1.py) | `InternVLAN1DualSystem`: wrapper model, `decide()` làm theo đúng evaluator upstream. **Dùng lại được cho Phase 2/4** | `internnav-vln` |
| [src/g1_vln/stage1_benchmark/phase1.py](../src/g1_vln/stage1_benchmark/phase1.py) | Đọc viewpoint và case, `analyse()`, `summarize()`, `write_report()` | `internnav-vln` |
| [src/g1_vln/stage1_benchmark/visualize.py](../src/g1_vln/stage1_benchmark/visualize.py) | Vẽ overlay 3 panel | `internnav-vln` |

Các script trong `stage1/scripts/` tự thêm `src/` vào `sys.path`, nên không cần `pip install`.

Upstream được dùng **nguyên trạng, không sửa**:
- `internnav/agent/internvla_n1_agent_realworld.py`: `InternVLAN1AsyncAgent.step_s2` / `step_s1` (prompt, lịch sử hội thoại, gọi model).
- `internnav/model/utils/vln_utils.py`: `traj_to_actions` (chuẩn hoá ngược trajectory, rời rạc hoá).
- Luồng S2 → look-down → S1 sao chép theo `internnav/habitat_extensions/vln/habitat_vln_evaluator.py`.

---

## 4. Bước 1 — Render viewpoint (Habitat)

### 4.1 Camera
Cấu hình khớp với evaluator VLN-CE của InternNav (`scripts/eval/configs/vln_r2r.yaml` cộng với mặc định của habitat-lab):

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Độ phân giải | 640 × 480 | `vln_r2r.yaml` |
| hfov | 79° | `vln_r2r.yaml` |
| Độ cao camera | 1.25 m | mặc định của habitat-lab (gần với camera trên đầu G1) |
| Góc cúi khi look-down | **30°** | evaluator gọi `LOOKDOWN` 2 lần, mỗi lần `tilt_angle = 15` |
| Intrinsic | `fx = fy = 320 / tan(39.5°) ≈ 388.2`, `cx = 319.5`, `cy = 239.5` | công thức `get_intrinsic_matrix` của InternNav |
| Depth | z-depth (m), clip [0, 10] | `max_depth: 10.0` |

Hằng số đặt ở `INTERNNAV_VLNCE_CAMERA` và `INTERNNAV_LOOK_DOWN_DEG` trong `camera.py`. Mỗi viewpoint có 4 sensor gắn trên cùng một agent (`rgb`, `depth`, `rgb_down`, `depth_down`), nên hai view có **cùng vị trí, chỉ khác pitch**.

### 4.2 Cách chọn viewpoint
Với mỗi scene trong `--scenes` (mặc định `apartment_1:4 van-gogh-room:2 skokloster-castle:2`):
1. Lấy `--candidates` (60) điểm ngẫu nhiên trên navmesh, mỗi điểm thử `--yaws` (12) hướng.
2. Tính điểm cho từng view: `median_depth(vùng giữa ảnh) × (1 − tỷ lệ pixel có depth < 0.5 m)`. Loại các view có median nhỏ hơn `--min-median-depth` (2 m).
3. Sắp xếp giảm dần theo điểm, lấy lần lượt các view cách nhau ít nhất `--min-separation` (1.5 m) cho đến khi đủ số lượng.

Mọi bước đều cố định theo `--seed` (0), nên render lại sẽ ra đúng các viewpoint cũ.

### 4.3 Output
```
data/processed/stage1/phase1_frames/
├── frames.json                    # danh sách tất cả meta.json
└── apartment_1_00/
    ├── rgb.png       depth.npy        # nhìn thẳng: uint8 480×640×3 / float32 480×640 (m)
    ├── rgb_down.png  depth_down.npy   # cúi 30°
    └── meta.json
```
Các trường trong `meta.json`: `frame_id`, `scene`, `scene_path`, `position` (toạ độ Habitat, y hướng lên), `yaw_rad`, `camera` (width, height, hfov_deg, height_m, pitch_deg_down, K), `look_down_deg`, `depth_units`, `view_median_depth_m`, `view_near_fraction`, `seed`.

Hiện có 8 viewpoint: 4 trong `apartment_1` (phòng kiểu office lounge, có sofa, bàn, đèn, rèm), 2 trong `van-gogh-room`, 2 trong `skokloster-castle` (sảnh lớn, nhiều bàn ghế).

---

## 5. Case và instruction

`stage1/configs/phase1_cases.yaml`:
```yaml
frames_dir: data/processed/stage1/phase1_frames
cases:
  - {frame: apartment_1_00, id: a00_table, instruction: "Walk forward past the white sofa and stop next to the coffee table."}
```
- `frame`: tên thư mục viewpoint. `id`: tên duy nhất, dùng làm tên file overlay và cho `--only`.
- 16 case (8 viewpoint × 2 instruction) được **viết tay sau khi xem ảnh nhìn thẳng**, nên mục tiêu luôn nằm trong ảnh hoặc ngay cạnh khung hình. Mỗi viewpoint có hai instruction trỏ tới hai mục tiêu khác nhau, để kiểm tra model có thực sự nhạy với instruction hay không.
- Nếu render lại với seed hoặc scene khác, viewpoint sẽ thay đổi và **phải viết lại instruction**.

---

## 6. Bước 2 — Một quyết định của DualVLN

`InternVLAN1DualSystem.decide(instruction, forward, look_down, K)` trong `internvla_n1.py`. Tham số `look_down` là một **callback**, chỉ được gọi khi S2 thực sự xin cúi camera. Ở Phase 1, callback này đọc `rgb_down.png`. Ở Phase 2, nó sẽ là lệnh cúi camera của simulator.

### 6.1 Thứ tự xử lý

| # | Bước | Đầu vào | Xử lý | Đầu ra |
|---|---|---|---|---|
| 0 | `reset()` | — | Xoá lịch sử hội thoại và frame. Chuyển thư mục debug của agent sang `agent_debug/<case>/` | — |
| 1 | **S2, nhìn thẳng** | RGB 640×480 | Resize về 384×384. Prompt: *"You are an autonomous navigation assistant. Your task is to <instruction>. Where should you go next … output the next waypoint's coordinates in the image … output STOP …"* kèm `you can see <image>.`. Greedy decoding, tối đa 128 token | Text, ví dụ `↓`, `←←←←`, `STOP` |
| 2 | Phân nhánh | Text | Không có chữ số: đổi mũi tên thành action (`STOP=0, ↑=1, ←=2, →=3, ↓=5`). Action đầu khác `↓` thì dừng ở đây với outcome `discrete` hoặc `stop` | — |
| 3 | **S2, nhìn xuống** | RGB cúi 30°, **không resize** | Nối tiếp hội thoại (assistant `↓`, user `you can see <image>.`) | Text `"a b"` |
| 4 | Pixel goal | `"a b"` | `u = a` (cột), `v = b` (hàng), toạ độ trên frame cúi 640×480. `generate_latents()` lấy latent của goal | `pixel_goal_uv`, latent |
| 5 | **S1** | latent, frame cúi | RGB resize 224² chia 255. Depth resize 224² **NEAREST**, đơn vị m, **clip ở 5 m**. Ảnh pixel-goal và ảnh hiện tại là cùng một frame (giống bước đầu của evaluator) | `dp_actions` (B mẫu × T bước × 3) |
| 6 | Hậu xử lý | `dp_actions` | `traj_to_actions`: chia (dx, dy) cho 4, cộng dồn, lấy trung bình các mẫu. Kèm một bản rời rạc hoá (0.25 m / 15°) để tham khảo | `trajectory` (T+1, 2), `trajectory_samples`, `trajectory_as_actions` |

### 6.2 Vì sao phải có bước look-down
Trong dữ liệu train (`internvla_n1_lerobot_dataset.py`), mẫu pixel goal luôn có dạng: assistant trả lời `↓`, user đưa ảnh cúi, assistant trả toạ độ `"a b"`. Vì vậy **model chỉ chọn pixel goal trên ảnh nhìn xuống**. Smoke test trước đây (`run_internvla_n1_sample_inference.py`) không có bước này, nên chỉ thấy action rời rạc.

### 6.3 Các khác biệt nhỏ so với evaluator gốc
- Evaluator dùng `random.choice(conjunctions)` cho câu "you can see …". Ở đây cố định câu đầu tiên (giống agent realworld) để kết quả tái lập được.
- Evaluator lọc depth bằng `filter_depth(blur_type=None)`. Depth render từ Habitat test scene gần như không có lỗ, nên bỏ qua bước này.
- `use_cache` và `past_key_values` không truyền vào (giống agent realworld). Với một quyết định thì kết quả không đổi.

---

## 7. Kiểm tra hình học

### 7.1 Quy ước (`camera.py`)
- **Body:** x tiến, y trái, z lên. Gốc nằm trên mặt sàn, ngay dưới camera.
- **Camera:** theo OpenCV (X phải, Y xuống, Z theo trục quang), đặt cao `height_m`, cúi `pitch`.
- **Pixel:** `u` là cột, `v` là hàng, gốc ở góc trên bên trái.
- Trajectory của S1 dùng hệ body (x tiến, y trái), giống `process_pixel_goal` của NavDP trong InternNav.

### 7.2 Các phép kiểm tra trong `analyse()`
1. **Chiếu ngược pixel goal:** lấy `depth[v, u]` trên frame cúi, đổi sang điểm `goal_body_xy` qua `pixel_to_body`.
2. **Độ khớp S2 → S1:** `heading_error_deg` là góc lệch giữa hướng tới `goal_body_xy` và hướng tới điểm cuối plan. Nếu nhỏ, S1 thực sự đi về chỗ S2 đã chỉ. `endpoint_gap_m` là khoảng cách giữa hai điểm này. S1 thường dừng trước goal 0.1–0.9 m, vì goal chỉ là một waypoint trung gian.
3. **Kiểm tra quy ước toạ độ:** `heading_error_swapped_deg` tính lại với cách hiểu ngược (`"a b"` là hàng rồi mới tới cột). Cách hiểu này phải luôn cho sai lệch lớn hơn. Đây là cách mình đã chốt quy ước `u = a`, vì hai đoạn code visualize của upstream vẽ ngược nhau.
4. **Độ phân tán của S1:** `s1_sample_end_spread_m` là khoảng cách trung bình từ điểm cuối của từng mẫu tới điểm cuối trung bình. Giá trị lớn nghĩa là S1 không chắc chắn.
5. **Chiếu plan lên ảnh:** `ground_to_pixel` chiếu từng điểm của plan lên ảnh cúi để vẽ overlay. Nếu đường cyan kết thúc ở vòng xanh lá thì hệ trục và intrinsic đều đúng.

---

## 8. Output

```
stage1/results/phase1_internvla_n1/<run>/
├── results.jsonl      # 1 dòng / case
├── summary.json       # số liệu tổng
├── report.md          # bảng tóm tắt dễ đọc
├── overlays/<case>.png
└── agent_debug/<case>/   # ảnh đầu vào S2 (debug_raw_*.jpg) + text S2 (llm_output_*.txt) do agent upstream ghi
```

### 8.1 `results.jsonl`

| Trường | Có khi | Ý nghĩa |
|---|---|---|
| `case_id`, `frame`, `instruction` | luôn có | Định danh của case |
| `outcome` | luôn có | `pixel_goal` / `discrete` / `stop` |
| `s2_calls[]` | luôn có | Mỗi lần gọi S2: `view` (forward/look_down), `text`, `actions`, `latency_s` |
| `actions` | discrete/stop | Tên action, ví dụ `["LEFT", "LEFT", "LEFT", "LEFT"]` |
| `goal_view` | pixel_goal | Frame mà pixel goal tham chiếu (thường là `look_down`) |
| `pixel_goal_uv` | pixel_goal | `[u, v]` trên frame đó |
| `pixel_goal_in_image` | pixel_goal | Goal có nằm trong ảnh không |
| `goal_depth_m`, `goal_body_xy` | pixel_goal | Depth tại goal, và goal chiếu ra mặt sàn (m) |
| `trajectory_xy` | pixel_goal | Plan (T+1, 2) trong hệ body (m) |
| `trajectory_end_xy`, `trajectory_len_m` | pixel_goal | Điểm cuối và độ dài của plan |
| `trajectory_as_actions` | pixel_goal | Plan rời rạc hoá theo bước 0.25 m / 15° |
| `heading_error_deg`, `endpoint_gap_m` | pixel_goal | Độ khớp S2 → S1 (mục 7.2) |
| `heading_error_swapped_deg` | pixel_goal | Kiểm tra quy ước toạ độ |
| `s1_latency_s`, `s1_num_samples`, `s1_sample_end_spread_m` | pixel_goal | Thời gian và độ phân tán của S1 |

### 8.2 `summary.json`
`num_cases`, `outcomes`, `pixel_goal_rate`, `s2_latency_s{mean,p95}`, `s1_latency_s_mean`, `trajectory_len_m_mean`, `trajectories_finite`, `pixel_goal_in_image_rate`, `heading_error_deg_median`, `heading_error_swapped_deg_median`, `endpoint_gap_m_median`, kèm đường dẫn model, case và frames.

### 8.3 Overlay
Ba panel. **Trái:** ảnh nhìn thẳng (S2 xem ảnh này đầu tiên). **Giữa:** ảnh mà goal tham chiếu, có vòng **xanh lá** là pixel goal và đường **cyan** là plan của S1 chiếu lên sàn. **Phải:** top-down, robot ở dưới cùng, lưới 1 m, phía trước là hướng lên. Dòng chữ bên dưới ghi câu trả lời S2, latency, điểm cuối và độ dài plan. Case `discrete` chỉ có panel trái.

### 8.4 Tiêu chí "pass" của Phase 1
- `trajectories_finite = true` và `pixel_goal_in_image_rate = 1.0`.
- `pixel_goal_rate > 0`, tức là nhánh S1 có chạy.
- `heading_error_deg_median` nhỏ (< 10°) và rõ ràng nhỏ hơn `heading_error_swapped_deg_median`.
- Trên overlay, đường cyan đi về phía vòng xanh lá, không xuyên tường hay vật cản rõ ràng.

---

## 9. Kết quả run tham chiếu

Run `20261005_183737`, 16 case, GPU RTX PRO 6000 Blackwell, flash-attention 2:

| Chỉ số | Giá trị |
|---|---|
| Outcome | **10 pixel_goal**, 6 discrete, 0 stop |
| Latency S2 | trung bình 0.17 s, p95 0.27 s (lần gọi đầu khoảng 1 s do warm-up) |
| Latency S1 | trung bình 0.08 s |
| Độ dài plan | trung bình 2.5 m |
| `heading_error_deg_median` | **1.9°** (cách hiểu ngược: 16.7°) |
| `endpoint_gap_m_median` | 0.44 m |
| Tính tái lập | S2 giống hệt giữa các lần chạy (greedy). S1 dao động khoảng ±0.1 m (diffusion có lấy mẫu) |

**Quan sát định tính.** Đây là các ứng viên cho bảng phân loại lỗi của Stage 1. Cần chạy closed-loop để kết luận.

| Case | Hiện tượng | Nhãn dự kiến |
|---|---|---|
| `a00_table` và `a00_plant` | Hai instruction khác nhau cho **cùng pixel goal** `(281, 180)` | IF: ít nhạy với instruction ở bước đầu |
| `s01_cabinet` | Tủ ở bên trái, nhưng goal cách 0.9 m thẳng phía trước | IF/PE: grounding sai hoặc model đi bước thăm dò |
| `a03_window` | Cửa sổ ở thẳng phía trước (sofa chắn đường), model rẽ phải | Chưa rõ: có thể đang vòng qua sofa |
| `a01_tv`, `v01_door` | "Turn left …" ra `←←←←` | Đúng như mong đợi |

---

## 10. Thêm case hoặc scene

- **Thêm instruction** cho viewpoint đã có: thêm một dòng vào `phase1_cases.yaml`, rồi chạy `bash stage1/scripts/run_phase1.sh --only <id>`.
- **Thêm viewpoint hoặc scene:** `--scenes apartment_1:6 van-gogh-room:2 …`, hoặc đổi `--seed`. Sau đó mở `rgb.png` của từng viewpoint mới để viết instruction. Scene phải là `.glb` có `.navmesh` đi kèm, nằm trong `habitat-test-scenes/`. Muốn dùng nơi khác thì sửa `SCENE_DIR`.
- **Đổi camera** (vd mô phỏng camera trên đầu G1): sửa `INTERNNAV_VLNCE_CAMERA` hoặc tạo `PinholeCamera` mới trong `camera.py`. Lưu ý đây là thay đổi **ngoài phân phối train** của DualVLN, nên dùng như một ablation.

---

## 11. Xử lý sự cố

| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| `CUDA requested but unavailable` | Terminal hoặc sandbox không thấy `/dev/nvidia*` | Chạy từ terminal thường, kiểm tra `nvidia-smi` |
| `viewpoints not rendered yet` | Chưa chạy bước 1, hoặc tên `frame` trong YAML không khớp | Chạy `run_phase1.sh` hoặc `PHASE1_RERENDER=1` |
| `[warn] <scene>: only k/N open viewpoints` | Scene nhỏ, khó tìm view có median depth ≥ 2 m | Giảm `--min-median-depth`/`--min-separation`, tăng `--candidates` |
| `KeyError: 'camera'` khi chạy bước 2 | Frames render bằng phiên bản script cũ | `PHASE1_RERENDER=1 bash stage1/scripts/run_phase1.sh` |
| Lỗi flash-attn | Wheel flash-attn không khớp | Thêm `--attention sdpa` |
| Đường cyan không kết thúc ở vòng xanh | Sai pitch, độ cao camera hoặc intrinsic giữa render và analyse | Kiểm tra `meta.json → camera` và `look_down_deg` |
| Xuất hiện thư mục `third_party/stage1/InternNav/test_data/<ts>` | `agent.reset()` của upstream tạo ra. Wrapper đã tự xoá thư mục rỗng này | Thư mục có file là do các script cũ tạo, có thể xoá tay |

---

## 12. Giới hạn và bước tiếp theo

**Giới hạn**
- Mỗi case chỉ có **một quyết định**, không có lịch sử frame, robot chưa di chuyển, nên **chưa có SR/SPL**.
- Chỉ có 3 scene test, và chỉ `apartment_1` giống office. Instruction do một người viết, nhãn đúng/sai về ngữ nghĩa mới là nhận xét bằng mắt.
- Camera dùng cấu hình Habitat (1.25 m, hfov 79°), chưa phải camera trên đầu G1.

**Phase 2: closed-loop trên Habitat.** Dùng lại `InternVLAN1DualSystem` trong một vòng lặp episode:
1. `policy.reset()` và đặt agent tại vị trí start.
2. Mỗi bước: `decide(instruction, forward=obs, look_down=sim_tilt_and_render, K)`.
3. Thực thi `trajectory_as_actions` (hoặc action rời rạc) bằng `MoveForward 0.25 m` / `Turn 15°` của Habitat, cho tới khi gặp STOP hoặc hết bước.
4. Tính SR/SPL/NE theo goal của episode, viết sẵn 3–5 episode trên `apartment_1`.

Phần cần thêm là phần giữ lịch sử frame giữa các bước (`step_no_infer`, `PLAN_STEP_GAP`) và chạy lại S1 theo frame mới khi đang bám theo một pixel goal cũ. Cả hai đều có trong `habitat_vln_evaluator.py`.
