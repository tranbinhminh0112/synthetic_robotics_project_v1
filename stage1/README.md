# Stage 1 — Deployment & Evaluation trên Unitree G1 (mô phỏng)

> **Mục tiêu Stage 1:** Tích hợp và benchmark **InternVLA-N1 DualVLN**, **StreamVLN** và **TIC-VLA** trên các kịch bản điều hướng của Unitree G1 trong mô phỏng. Xác định các lỗi bám theo instruction, lỗi perception, độ lệch quỹ đạo và các kiểu thất bại điều hướng, trong các môi trường office có kiểm soát.

README này mô tả **cần gì**, **kiến trúc ra sao** và **đi theo thứ tự nào**. Mô hình triển khai đầu tiên là **InternVLA-N1 DualVLN**. StreamVLN và TIC-VLA dùng lại cùng hạ tầng thông qua adapter riêng của từng model.

Tài liệu liên quan:

| File | Nội dung |
|---|---|
| [UPSTREAM_SETUP.md](UPSTREAM_SETUP.md) | Tải code/checkpoint, cài environment theo hướng dẫn gốc của từng repo |
| [PHASE1.md](PHASE1.md) | Phase 1: luồng dual-system của DualVLN trên RGB-D thật, chi tiết từng bước và kết quả |
| [LOCAL_RUNTIME.md](LOCAL_RUNTIME.md) | Audit những gì đã thực sự chạy được trên workstation này |
| [TRANSFER_CHECKLIST.md](TRANSFER_CHECKLIST.md) | Chuyển môi trường sang máy GPU khác |
| [configs/benchmark.yaml](configs/benchmark.yaml) | Protocol benchmark chung cho G1 (đang là bản nháp) |
| [../docs/architecture.md](../docs/architecture.md) | Ranh giới điều khiển và hợp đồng dữ liệu giữa các stage |

---

## 1. Trạng thái hiện tại (2026-10-04)

| Thành phần | Trạng thái | Ghi chú |
|---|---|---|
| Code InternNav @ `7a5c624` | ✅ | `third_party/stage1/InternNav/` |
| Checkpoint DualVLN (8.38B) và DepthAnythingV2 | ✅ | `data/raw/stage1/internvla_n1_dualvln/`, `InternNav/checkpoints/` |
| Env `internnav-vln` (py3.10, torch 2.7.1+cu128, flash-attn) | ✅ | Chạy được trên RTX PRO 6000 Blackwell (sm_120) |
| Env `internnav-habitat` (py3.9, habitat-sim 0.2.4) | ⚠️ | Đã cài xong, chưa chạy episode nào |
| Inference 1 frame của DualVLN | ✅ | Phase 1 đã xong (2026-10-05): chạy đủ luồng S2 → look-down → pixel goal → S1 → trajectory trên RGB-D thật của Habitat. Xem Phase 1 ở mục 4 |
| Reproduction trên Habitat R2R | ❌ | Thiếu scene Matterport3D |
| Simulator G1 (MuJoCo, model G1, controller, camera, scene office) | ❌ | Chưa có gì. `src/g1_vln/stage3_simulation/` đang trống |
| Adapter, runner, scorer, logger | ❌ | `src/g1_vln/stage1_benchmark/` đang trống |
| StreamVLN: inference 1 frame | ✅ | Ra `→→→→` (generate 0.54 s, SDPA). Chưa chạy episode nào |
| TIC-VLA: inference 1 frame (không cần Isaac) | ✅ | Ra 3 waypoint dạng text kèm 30 waypoint từ action expert (1.8 s). Isaac Sim vẫn segfault ở bước render RTX |

---

## 2. Những thứ cần chuẩn bị

### 2.1 Phần cứng và hệ thống

| Hạng mục | Yêu cầu | Hiện có |
|---|---|---|
| GPU | ≥ 24 GB VRAM cho DualVLN bf16. Chạy cả sim lẫn model trên cùng máy thì nên ≥ 48 GB | RTX PRO 6000 Blackwell 96 GB ✅ |
| Driver / CUDA | Driver hỗ trợ sm_120, PyTorch build cu128 | Driver 595.84 ✅ |
| Ổ đĩa | ~150 GB cho checkpoint và dữ liệu, cộng thêm log/video benchmark (~1–5 GB cho mỗi 100 episode có video) | Còn trống 636 GB ✅ |
| Hiển thị | Render headless bằng EGL (MuJoCo `MUJOCO_GL=egl`, Habitat headless) | Cần kiểm tra |

### 2.2 Software và environment

Mỗi model có stack Python riêng, **không được gộp chung**:

| Env | Dùng cho | Trạng thái |
|---|---|---|
| `stage1/envs/internnav-vln` | Policy server của DualVLN | ✅ |
| `stage1/envs/internnav-habitat` | Reproduction DualVLN trên Habitat | ✅ đã cài |
| `stage1/envs/g1-sim` *(mới)* | MuJoCo, G1, locomotion policy, runner, scorer | ❌ cần tạo: Python 3.10, `mujoco>=3`, `torch` (CPU là đủ cho locomotion policy), `numpy`, `pyzmq`/`msgpack`, `opencv-python`, `pyyaml` |
| `stage1/envs/streamvln-blackwell` | Policy server của StreamVLN | ✅ |
| Isaac Sim 5.1 / TIC-VLA env | Policy server của TIC-VLA | ⚠️ |

### 2.3 Model và dữ liệu

| Asset | Dùng để | Trạng thái |
|---|---|---|
| `InternRobotics/InternVLA-N1-DualVLN` | Model chính | ✅ |
| `depth_anything_v2_metric_hypersim_vits.pth` | Phụ thuộc của InternNav | ✅ |
| Episode VLN-CE R2R/RxR | Reproduction | ✅ |
| Scene Matterport3D (`mp3d`) | Reproduction để so với số liệu trong paper | ❌ cần ký ToS của Matterport. **Nên xin**, vì không có nó thì không biết được G1 làm model kém đi bao nhiêu |
| Habitat test scenes | Smoke test closed-loop không cần MP3D | ✅ |

### 2.4 Asset cho G1 (chưa có, cần chuẩn bị)

| Asset | Gợi ý nguồn | Ghi chú |
|---|---|---|
| Model MJCF của G1 | `unitreerobotics/unitree_mujoco` hoặc `google-deepmind/mujoco_menagerie` (`unitree_g1`) | Ghi lại revision. Chọn bản DOF (12/23/29) khớp với locomotion policy |
| Locomotion policy nhận lệnh vận tốc | `unitreerobotics/unitree_rl_gym`: có pretrained policy cho G1 và script deploy trên MuJoCo | Đầu vào là lệnh `(vx, vy, ωz)`, chạy ~50 Hz. **Phải kiểm tra riêng trước khi nối VLN vào** |
| Camera RGB-D gắn trên đầu | G1 thật dùng Intel RealSense D435i | Cấu hình `640×480`, `hfov≈79°` để khớp với dữ liệu DualVLN đã học (`vln_r2r.yaml`). Ghi lại extrinsic camera→base |
| Scene office | Tự dựng MJCF: tường, cửa, hành lang, cộng mesh nội thất (ghế, bàn, màn hình, thùng rác màu, cây...) | Landmark phải **nhìn thấy được và gọi tên được** trong instruction. Đặt version cho scene (`scene_revision`) |
| Bản đồ chiếm chỗ (occupancy map) và đường đi tham chiếu | Tạo từ scene. Dùng A* để ra route tham chiếu | Chỉ dùng cho scorer và oracle, **không được đưa vào policy** |

### 2.5 Các quyết định cần chốt trước khi code

| # | Quyết định | Đề xuất |
|---|---|---|
| D1 | Simulator cho G1 | **MuJoCo**: nhẹ, đã ghi trong `benchmark.yaml`, có sẵn locomotion G1. Isaac Sim để sau (đang crash RTX) |
| D2 | Kiểu output của DualVLN dùng cho G1 | **Chính:** dual-system, trajectory → `(v, ω)`. **Đối chứng:** action rời rạc của S2. Chạy cả hai để biết S1 đóng góp bao nhiêu |
| D3 | Đồng bộ giữa sim và inference | **Lockstep:** sim tạm dừng khi model đang suy luận, để công bằng giữa các model. **Realtime:** chạy riêng như một ablation để đo ảnh hưởng của latency |
| D4 | Bán kính tính là thành công | R2R dùng 3.0 m, quá rộng cho office. Đề xuất **1.0 m** và ghi vào `benchmark.yaml` |
| D5 | Giới hạn lệnh vận tốc | `v ∈ [0, 0.5] m/s`, `ω ∈ [-0.5, 0.5] rad/s`, khớp với `trajectory_tovw` của InternNav. Đồng thời phải nằm trong miền lệnh mà locomotion policy đã được huấn luyện |
| D6 | Xin MP3D | Có. Làm song song, không chặn các bước khác |

---

## 3. Kiến trúc

### 3.1 Nguyên tắc

1. **Tách rõ ranh giới điều khiển.** Model VLN chỉ sinh ý định điều hướng (waypoint, action, trajectory). Adapter chuyển ý định đó thành lệnh `(v, ω)` đã được kiểm tra giới hạn. Locomotion controller của G1 lo phần thăng bằng và điều khiển khớp. VLN **không bao giờ** gửi lệnh trực tiếp tới khớp.
2. **Mỗi model là một process riêng, chạy trong env riêng.** Model là *policy server*. Simulator là *client*. Hai bên giao tiếp qua ZMQ (REQ/REP). Không phải gộp stack Python, và thay model mà không phải sửa sim.
3. **Mọi model dùng chung một bộ episode, cùng controller, cùng camera, cùng scorer.** Chỉ có adapter là khác nhau.
4. **Dữ liệu oracle tách hẳn khỏi policy.** Map, route tham chiếu và goal chỉ đi vào scorer.
5. **Log đủ để chẩn đoán.** Mỗi lần thất bại phải truy được nguồn gốc: model, adapter, controller hay sim.

### 3.2 Sơ đồ tổng thể

```
                    ┌──────────────────────────── env: g1-sim (MuJoCo) ──────────────────────────────┐
                    │                                                                                 │
 episodes/*.yaml ──►│  Episode Runner ──reset(seed, start_pose)──► G1 Office Sim (MuJoCo)             │
 (instruction,      │       │                                      ├─ physics 500 Hz                  │
  start, goal,      │       │                                      ├─ G1 locomotion policy 50 Hz ◄──┐ │
  landmarks)        │       │                                      └─ head RGB-D camera  ~5–10 Hz    │ │
                    │       │  obs = {rgb, depth_m, K, pose, t}           │                         │ │
                    │       ▼                                              ▼                         │ │
                    │  Policy Client ◄──────────────────────────── Observation Builder              │ │
                    │       │  ▲                                                                     │ │
                    │       │  │ action (đã chuẩn hoá)                                               │ │
                    │       │  └──────────── Command Mapper + Safety Filter ──── (v, ω) ─────────────┘ │
                    │       │                (trajectory→vω, discrete→motion primitive, clip, e-stop)  │
                    │       │                                                                         │
                    │       ├──► Step Logger (JSONL + frame + video)                                  │
                    │       └──► Scorer (SR, SPL, NE, nDTW, collision, fall, latency) ◄── oracle map  │
                    └───────┼─────────────────────────────────────────────────────────────────────────┘
                            │ ZMQ REQ/REP (msgpack)
        ┌───────────────────┼──────────────────────────┬──────────────────────────────┐
        ▼                   ▼                          ▼                              ▼
 ┌──────────────┐   ┌────────────────┐        ┌────────────────┐            (sau này) model mới
 │ DualVLN      │   │ StreamVLN      │        │ TIC-VLA        │
 │ server       │   │ server         │        │ server         │
 │ env:         │   │ env: streamvln │        │ env: tic-vla   │
 │ internnav-vln│   │ -blackwell     │        │                │
 │ S2 (~1 s) +  │   │                │        │                │
 │ S1 (nhanh)   │   │                │        │                │
 └──────────────┘   └────────────────┘        └────────────────┘
                            │
                            ▼
               Failure Analyzer + Report (bảng metric, phân loại lỗi, video)
```

### 3.3 Interface chung: policy server

Mọi server phải tuân theo **cùng một giao thức**. Adapter phía server làm nhiệm vụ chuyển đổi từ interface này sang API riêng của model.

```python
# request: client -> server
{"type": "reset", "episode_id": str, "instruction": str}
{"type": "step",
 "step": int, "t_sim": float,
 "rgb": uint8[H, W, 3],            # 640x480
 "depth": float32[H, W],           # mét, 0 = không có giá trị
 "K": float[3, 3],                 # intrinsic
 "pose": float[4, 4],              # base trong world (odom), chỉ đưa vào nếu model cần
}

# response: server -> client
{"kind": "discrete" | "trajectory" | "velocity" | "stop",
 "discrete": [int] | None,          # 0 STOP, 1 ↑ 0.25 m, 2 ← 15°, 3 → 15°, 5 ↓ nhìn xuống
 "trajectory": float[T, 3] | None,  # (dx, dy, dθ) trong frame của base
 "velocity": [v, w] | None,
 "debug": {"vlm_text": str, "pixel_goal": [u, v] | None, "s2_called": bool,
           "latency_ms": {"s2": float, "s1": float}}}
```

### 3.4 Luồng của DualVLN trong một episode

```
reset(instruction)
loop mỗi chu kỳ VLN (vd 5 Hz, lockstep):
  1. Sim render RGB-D ở camera trên đầu, kèm pose
  2. Server: agent.step(rgb, depth, pose, instruction, K)
       ├─ nếu chưa có output S2 → System-2 (Qwen-VL, ~1 s)
       │     ├─ ra pixel goal → latent → System-1 sinh trajectory (32 bước)
       │     └─ hoặc ra action rời rạc (←/→/↑/STOP/↓)
       └─ nếu đã có latent → chỉ chạy System-1 (nhanh), cập nhật trajectory
  3. Client: Command Mapper
       ├─ trajectory → trajectory_tovw → (v, ω), clip theo D5
       ├─ discrete   → motion primitive có đóng vòng theo odometry
       │               (↑: đi tới khi được 0.25 m, ←/→: quay tới khi được 15°)
       └─ STOP       → v = ω = 0, kết thúc episode
  4. Locomotion policy chạy 50 Hz với lệnh (v, ω) cho tới chu kỳ VLN kế tiếp
  5. Kiểm tra điều kiện kết thúc: STOP, timeout, ngã (chiều cao base < ngưỡng),
     va chạm liên tục, ra khỏi map
  6. Ghi log của bước
end → Scorer → episode_summary.json
```

### 3.5 Cấu trúc code dự kiến

```
src/g1_vln/
├── stage3_simulation/            # nền tảng sim, dùng chung cho Stage 1 và Stage 3
│   ├── assets/g1/                # MJCF của G1 (đã pin revision)
│   ├── assets/scenes/office_v1/  # MJCF office, mesh, landmark.yaml, occupancy.png
│   ├── g1_env.py                 # reset(seed, pose), step(cmd), render_rgbd(), get_pose()
│   ├── locomotion.py             # wrapper cho policy đi bộ: (vx, vy, ωz) -> torque/PD target
│   ├── camera.py                 # intrinsic, extrinsic, nhiễu depth (tuỳ chọn)
│   └── oracle.py                 # occupancy map, A* route tham chiếu, khoảng cách geodesic
└── stage1_benchmark/
    ├── protocol.py               # schema của request/response, codec msgpack
    ├── servers/
    │   ├── base_server.py        # vòng lặp ZMQ, đo latency
    │   ├── internvla_n1.py       # bọc InternVLAN1AsyncAgent (chạy trong env internnav-vln)
    │   ├── streamvln.py
    │   └── tic_vla.py
    ├── command_mapper.py         # discrete/trajectory -> (v, ω), safety filter
    ├── episodes.py               # đọc và kiểm tra episodes/*.yaml
    ├── runner.py                 # vòng lặp closed-loop, lockstep hoặc realtime
    ├── logger.py                 # step JSONL, frame, video có overlay
    ├── scorer.py                 # metric (mục 5)
    ├── failure_taxonomy.py       # gán nhãn tự động và schema nhãn thủ công
    └── report.py                 # bảng tổng hợp, so sánh các model

stage1/
├── configs/benchmark.yaml        # protocol chung (cần điền đủ)
├── configs/models/*.yaml         # cấu hình riêng từng model (checkpoint, resize, history...)
├── episodes/office_v1/*.yaml     # bộ episode
└── results/<run_id>/             # output (mục 6)
```

---

## 4. Lộ trình triển khai (DualVLN trước)

Mỗi phase có **đầu ra** và **điều kiện hoàn thành**. Chưa đạt điều kiện hoàn thành thì không sang phase sau.

### Phase 0 — Môi trường và asset ✅ (cơ bản đã xong)
- Đã có: env `internnav-vln`, checkpoint, smoke inference.
- Còn lại: chốt các quyết định D1–D6. Gửi yêu cầu MP3D.

### Phase 1 — Chạy được nhánh dual-system với RGB-D thật ✅ (2026-10-05)
Chi tiết luồng, các trường output và kết quả: **[PHASE1.md](PHASE1.md)**.

```bash
bash stage1/scripts/run_phase1.sh      # render RGB-D từ Habitat test scenes, rồi chạy 16 case DualVLN
```

- Luồng: S2 (frame nhìn thẳng) → `↓` → S2 (frame cúi 30°) → pixel goal → S1 → trajectory. Làm theo đúng `habitat_vln_evaluator.py` của InternNav.
- Run `20261005_183737`: 10/16 case ra pixel goal kèm trajectory hợp lệ, 6/16 ra action rời rạc. S2 ~0.17 s, S1 ~0.08 s. Sai lệch hướng giữa S2 và S1 có trung vị 1.9°.
- Code dùng lại được cho các phase sau: `src/g1_vln/common/camera.py` (camera và hệ trục), `src/g1_vln/stage1_benchmark/internvla_n1.py` (`InternVLAN1DualSystem.decide`).

### Phase 2 — Closed-loop trên Habitat (kiểm tra pipeline, chưa cần G1)
- Viết 3–5 episode tự tạo trên habitat-test-scenes (theo format VLN-CE). Chạy `scripts/eval/configs/habitat_dual_system_cfg.py`.
- Khi có MP3D: chạy một tập con nhỏ của R2R `val_unseen` (vd 50 episode) và so SR/SPL với paper.
- **Hoàn thành khi:** evaluator ra metric cho từng episode, có video, kết quả chạy lại được khi cố định seed.

### Phase 3 — Nền tảng G1 trong MuJoCo
1. Load G1 vào MuJoCo, robot đứng vững 60 giây.
2. Gắn locomotion policy. Kiểm tra bám lệnh: chạy các lệnh `(v, ω)` mẫu (đi thẳng, quay tại chỗ, đi vòng cung) và đo sai số giữa vận tốc lệnh và vận tốc thực, số lần ngã.
3. Gắn camera RGB-D trên đầu. Kiểm tra intrinsic bằng cách chiếu điểm 3D đã biết lên ảnh, kiểm tra depth tính bằng mét, đo độ rung ảnh khi robot bước.
4. Dựng `office_v1`: 2–3 phòng, hành lang, cửa, khoảng 10 landmark có tên. Tạo occupancy map và A*.
- **Hoàn thành khi:** chạy được script teleop hoặc A*-follower đưa G1 đi hết một route tham chiếu mà không ngã. Đây là **baseline oracle**, chứng minh controller và scene không phải nguyên nhân gây lỗi.

### Phase 4 — Adapter, policy server và runner
- Viết `protocol.py`, `servers/internvla_n1.py`, `command_mapper.py`, `runner.py` (lockstep).
- Kiểm tra quy ước hệ trục: camera (OpenCV) ↔ base ↔ world. Kiểm tra dấu của ω và đơn vị của trajectory.
- **Hoàn thành khi:** DualVLN chạy hết 1 episode trên G1 mà không crash. Log có đủ các trường ở mục 6. Video có overlay pixel goal và trajectory.

### Phase 5 — Episode, scorer, logging
- Viết bộ episode `office_v1` (mục 5.1). Điền đầy đủ `benchmark.yaml`.
- Viết `scorer.py` và kiểm tra nó bằng chính baseline oracle (oracle phải có SR ≈ 100%).
- **Hoàn thành khi:** chạy pilot 5 episode × 1 seed, kết quả khớp khi chạy lại.

### Phase 6 — Benchmark và phân tích lỗi
- DualVLN ở hai chế độ, dual-system và discrete, với toàn bộ episode × 3 seed.
- Gán nhãn lỗi (mục 5.3): tự động trước, rồi người xem video xác nhận.
- Sau đó lặp lại với StreamVLN và TIC-VLA, **chỉ viết thêm server/adapter**.
- **Hoàn thành khi:** có bảng metric, bảng phân bố lỗi theo model và theo loại kịch bản, cùng 3–5 video minh hoạ cho mỗi loại lỗi.

---

## 5. Protocol đánh giá

### 5.1 Các kịch bản office có kiểm soát

Mỗi kịch bản có khoảng 5 episode (khác start/goal), mỗi episode chạy 3 seed.

| Mã | Kịch bản | Năng lực cần kiểm tra |
|---|---|---|
| O1 | Đi thẳng tới một landmark ("go to the red bin") | Grounding cơ bản, dừng đúng chỗ |
| O2 | Rẽ tại landmark ("turn left at the plant, stop at the desk") | Thứ tự các bước, hướng trái/phải |
| O3 | Đi qua cửa sang phòng khác | Đi qua chỗ hẹp, nhớ phần instruction đã làm |
| O4 | Instruction dài, nhiều bước (≥ 3 landmark) | Theo dõi tiến độ, không bỏ qua bước nào |
| O5 | Có vật gây nhiễu (2 ghế giống nhau, chỉ một cái đúng) | Perception và định danh đúng đối tượng |
| O6 | Hành lang hẹp hoặc có vật cản tĩnh | Tránh va chạm, chất lượng trajectory |
| O7 | Đổi ánh sáng hoặc texture | Độ bền của perception |
| O8 | Người di chuyển (vật cản động) | Phản ứng với vật cản động (TIC-VLA nhắm tới kịch bản này) |

Format của một episode:

```yaml
episode_id: office_v1/O2/003
scene: office_v1@<revision>
seed: 0
start_pose: {x: 1.2, y: -3.0, yaw_deg: 90}
goal: {x: 6.5, y: 2.1, radius_m: 1.0}
instruction: "Walk forward past the meeting table, turn left at the plant, and stop next to the standing desk."
landmarks_in_order: [meeting_table, plant, standing_desk]
reference_path: auto_astar      # scorer tự sinh từ occupancy map
max_steps: 300                  # số chu kỳ VLN
max_time_s: 180
tags: [turn, multi_step]
```

### 5.2 Metric

| Metric | Định nghĩa |
|---|---|
| SR | Model ra STOP khi cách goal ≤ `radius_m` |
| OSR | Có lúc nào đó robot vào được trong `radius_m` |
| NE (m) | Khoảng cách geodesic tới goal tại thời điểm dừng |
| SPL | SR × (độ dài route tham chiếu / max(độ dài thực đi, độ dài route tham chiếu)) |
| nDTW / SDTW | Mức bám route tham chiếu (đo độ lệch quỹ đạo) |
| Landmark order acc. | Tỷ lệ landmark được đi qua (trong bán kính 1.5 m) đúng thứ tự |
| Collisions | Số lần va chạm và thời gian tiếp xúc |
| Falls | G1 ngã (chiều cao base < ngưỡng, hoặc góc roll/pitch quá lớn) |
| Timeout rate | Hết `max_steps` hoặc `max_time_s` |
| Stop accuracy | STOP quá sớm, STOP quá muộn, hoặc không bao giờ STOP |
| Latency | p50/p95 của S2, S1 và toàn chu kỳ (ms). Số lần gọi S2 mỗi episode |
| Cmd tracking err. | Sai số giữa `(v, ω)` lệnh và vận tốc thực của G1. Dùng để tách lỗi do controller |

### 5.3 Phân loại lỗi

Mỗi episode thất bại được gán **một nhãn chính** và có thể thêm nhãn phụ. Bằng chứng lấy từ log và video.

| Nhóm | Mã | Mô tả | Tín hiệu để phát hiện |
|---|---|---|---|
| **Instruction-following** | IF-1 | Rẽ sai hướng | Hướng rẽ thực tế ngược với route tham chiếu tại landmark |
| | IF-2 | Bỏ qua hoặc làm sai thứ tự một bước con | Landmark order acc. < 1 |
| | IF-3 | Dừng sớm | Có STOP, NE > radius, OSR = 0 |
| | IF-4 | Đi quá goal hoặc không dừng | OSR = 1 nhưng SR = 0, hoặc timeout |
| **Perception** | PE-1 | Nhận nhầm landmark hoặc bị vật gây nhiễu đánh lừa | Pixel goal rơi vào sai object (cần segmentation GT từ sim) |
| | PE-2 | Pixel goal rơi vào sàn hoặc tường vô nghĩa | Depth tại pixel goal không hợp lệ, hoặc điểm 3D nằm ngoài vùng đi được |
| | PE-3 | Nhạy với ánh sáng hoặc texture | Chỉ thất bại ở biến thể O7 |
| **Trajectory deviation** | TD-1 | Trajectory của S1 đâm vào vật cản | Waypoint của trajectory nằm trong ô bị chiếm của occupancy map |
| | TD-2 | Bám lệnh kém (do controller, không phải do model) | Cmd tracking err. vượt ngưỡng |
| | TD-3 | Dao động hoặc đi zig-zag | Tổng `|Δyaw|` lớn, nDTW thấp dù vẫn đến được goal |
| **Navigation failure** | NF-1 | Va chạm và kẹt | Va chạm liên tục, vận tốc thực ≈ 0 |
| | NF-2 | G1 ngã | Có sự kiện ngã |
| | NF-3 | Lạc, đi vòng | Quãng đường đi được ≫ route tham chiếu, đi lặp lại cùng vùng |
| **System** | SY-1 | Latency làm lệnh bị cũ | Chỉ thất bại ở chế độ realtime |
| | SY-2 | Lỗi adapter hoặc hệ trục | Phát hiện qua baseline oracle hoặc kiểm tra overlay |

Quy tắc: đã có TD-2, NF-2 hoặc SY-2 thì **không được đổ lỗi cho model** trước khi sửa xong hạ tầng.

---

## 6. Output và logging

```
stage1/results/<run_id>/                 # run_id = <date>_<model>_<mode>_<git-sha>
├── run_manifest.json                    # model, revision checkpoint, commit code, benchmark.yaml,
│                                        # revision scene/G1/controller, chế độ lockstep/realtime, GPU
├── episodes/<episode_id>/seed_<k>/
│   ├── steps.jsonl                      # một dòng cho mỗi chu kỳ VLN
│   ├── frames/{rgb_0001.jpg, depth_0001.npy}   # tuỳ chọn, mặc định lấy mẫu thưa
│   ├── video_overlay.mp4                # RGB + pixel goal + trajectory + lệnh (v, ω)
│   ├── topdown.png                      # quỹ đạo thực so với route tham chiếu trên occupancy map
│   └── summary.json                     # metric, lý do kết thúc, nhãn lỗi tự động
├── metrics.csv                          # một dòng cho mỗi (episode, seed)
├── failure_labels.csv                   # nhãn tự động và nhãn đã người xác nhận
└── report.md                            # bảng tổng hợp
```

Các trường của `steps.jsonl`: `step, t_sim, t_wall, pose_before, pose_after, s2_called, vlm_text, pixel_goal, trajectory, discrete_actions, cmd_v, cmd_w, actual_v, actual_w, collision, latency_ms{s2,s1,total}, frame_ref`.

---

## 7. Lệnh dùng hằng ngày

Đã chạy được:

```bash
# Smoke inference DualVLN (S2, depth giả)
HF_HOME="$PWD/stage1/cache/huggingface" HF_HUB_OFFLINE=1 \
  stage1/envs/internnav-vln/bin/python stage1/scripts/run_internvla_n1_sample_inference.py

# Smoke inference StreamVLN (1 frame, cùng ảnh và instruction)
HF_HOME="$PWD/stage1/cache/huggingface" HF_HUB_OFFLINE=1 \
  stage1/envs/streamvln-blackwell/bin/python stage1/scripts/run_streamvln_sample_inference.py

# Smoke inference TIC-VLA (1 frame, không cần Isaac)
HF_HOME="$PWD/stage1/cache/huggingface" HF_HUB_OFFLINE=1 \
  /home/ubuntu/miniforge3/envs/tic-vla/bin/python stage1/scripts/run_ticvla_sample_inference.py
```

Cả ba script nhận `--image` và `--instruction`, ghi kết quả vào `stage1/results/<model>/last_sample_inference.json`. Lưu ý: `--depth-meters` của DualVLN hiện **chỉ nhận một số** (depth giả, đồng đều). Phase 1 cần thêm tham số để nạp depth map thật (`.npy`, đơn vị mét).

Dự kiến, sau khi xong Phase 4–6:

```bash
# Terminal 1: policy server (env của model)
stage1/envs/internnav-vln/bin/python -m g1_vln.stage1_benchmark.servers.internvla_n1 \
  --config stage1/configs/models/internvla_n1_dual.yaml --port 5555

# Terminal 2: sim và runner (env g1-sim)
stage1/envs/g1-sim/bin/python -m g1_vln.stage1_benchmark.runner \
  --benchmark stage1/configs/benchmark.yaml --episodes stage1/episodes/office_v1 \
  --policy tcp://localhost:5555 --mode lockstep --seeds 0 1 2

# Tổng hợp
stage1/envs/g1-sim/bin/python -m g1_vln.stage1_benchmark.report stage1/results/<run_id>
```

---

## 8. Rủi ro và lưu ý

- **Khoảng cách miền (domain gap).** DualVLN được huấn luyện với camera ở độ cao và góc nhìn của Habitat hoặc robot bánh xe. Camera trên đầu G1 cao hơn và rung khi bước. Nên làm ablation về độ cao và góc pitch của camera.
- **Kết quả không so trực tiếp được.** Số liệu trên Habitat/MP3D và số liệu trên G1/MuJoCo phải báo cáo ở hai bảng riêng.
- **Locomotion policy là biến gây nhiễu.** Luôn chạy baseline oracle (A*-follower) trên cùng episode, để biết trần thành công khi model không mắc lỗi nào.
- **Công bằng giữa các model.** Ghi lại preprocessing riêng của từng model (resize, số frame history). Không chỉnh episode theo một model cụ thể.
- **Tính tái lập.** Pin revision của checkpoint, code, scene, MJCF G1 và controller trong `run_manifest.json`. Cố định seed.
- **TIC-VLA trên Isaac.** Crash RTX là vấn đề riêng. Hướng ưu tiên là cho TIC-VLA chạy qua cùng runner MuJoCo bằng adapter, thay vì phụ thuộc vào Isaac.
