# InternVLA-N1 DualVLN — hợp đồng vào/ra

Mọi con số dưới đây **đọc trực tiếp từ source**, kèm đường dẫn file và số dòng.
Chỗ nào không suy ra được từ source thì ghi rõ ở mục [Chưa chắc chắn](#8-chưa-chắc-chắn).

| | |
|---|---|
| Repo | `third_party/stage1/InternNav` @ `7a5c6240` (2026-03-10) |
| Checkpoint | `data/raw/stage1/internvla_n1_dualvln` (16 GB, 8.38 B tham số) |
| Env | `stage1/envs/internnav-vln` — py 3.10.21, torch 2.7.1+cu128, transformers 4.51.0, flash-attn 2.8.3 |
| File chính | `internnav/agent/internvla_n1_agent_realworld.py`, `internnav/habitat_extensions/vln/habitat_vln_evaluator.py`, `internnav/model/utils/vln_utils.py` |

---

## 1. Kiến trúc hai hệ thống

Model **không** phải một hàm `ảnh + câu lệnh → hành động`. Nó là hai hệ thống nối tiếp:

```
          ảnh nhìn thẳng + instruction + lịch sử
                          │
                    ┌─────▼─────┐
                    │    S2     │  Qwen2.5-VL, sinh văn bản, greedy
                    └─────┬─────┘
          ┌───────────────┼────────────────┐
          │               │                │
     "STOP"/"←"/      "↓" (xin cúi)    "a b" (toạ độ pixel)
      "→"/"↑"              │                │
          │          ảnh cúi 30° ──► S2 ────┘
          │                                 │
   hành động rời rạc                  latent của pixel goal
                                            │
                                      ┌─────▼─────┐
                                      │    S1     │  diffusion policy
                                      └─────┬─────┘
                                       quỹ đạo (nhiều mẫu)
```

Hệ quả thực tế: **một lần gọi model có thể trả về ba kiểu output khác nhau.** Adapter phải xử lý cả ba, không được giả định luôn có quỹ đạo.

---

## 2. Đầu vào

### 2.1 Ảnh cho S2

| Mục | Giá trị | Nguồn |
|---|---|---|
| Kích thước đưa vào | **384 × 384** | `resize_w`/`resize_h`, `scripts/eval/configs/habitat_dual_system_cfg.py:11-12` |
| Phép resize | `PIL.Image.resize` mặc định (bilinear), **không giữ tỷ lệ** | `internvla_n1_agent_realworld.py:116-117` |
| Định dạng | RGB uint8 → `PIL.Image.convert('RGB')` | cùng chỗ |
| Nguồn gốc dữ liệu train | 640 × 480, **hfov 79°**, depth 0–10 m | `scripts/eval/configs/vln_r2r.yaml:24-32` |
| Chiều cao camera | **1.25 m** (mặc định habitat-lab) | ghi nhận ở Phase 1, `stage1/PHASE1.md` |

Ảnh 640×480 (tỷ lệ 4:3) bị ép thành 384×384 (1:1), tức **méo theo chiều ngang**. Đây là hành vi của chính upstream, không phải lỗi; giữ nguyên để không lệch khỏi phân phối train.

### 2.2 Lịch sử frame

```python
# internvla_n1_agent_realworld.py:185
history_id = np.unique(np.linspace(0, self.episode_idx - 1, self.num_history, dtype=np.int32)).tolist()
self.input_images = [self.rgb_list[i] for i in history_id] + cur_images
```

- `num_history = 8` (`habitat_dual_system_cfg.py:10`).
- Lịch sử **không phải 8 frame gần nhất**. Nó là 8 mốc **trải đều** từ frame 0 tới frame hiện tại. Đi càng lâu thì các mốc càng thưa, và frame đầu episode **luôn** nằm trong đầu vào.
- `np.unique` nên khi episode ngắn hơn 8 bước, số ảnh sẽ **ít hơn** 8.
- Mọi frame đều được đẩy vào `rgb_list` kể cả những bước không gọi S2 (`step_no_infer`, dòng 114-119), nên lịch sử liên tục ngay cả khi S2 chạy thưa.

### 2.3 Prompt

Chuỗi gốc, nguyên văn (`internvla_n1_agent_realworld.py:49`, trùng với `habitat_vln_evaluator.py:140`):

```
You are an autonomous navigation assistant. Your task is to <instruction>. Where should you go next to stay on track? Please output the next waypoint's coordinates in the image. Please output STOP when you have successfully completed the task.
```

- `<instruction>.` (kèm dấu chấm) bị thay bằng instruction của người dùng: `sources[0]["value"].replace('<instruction>.', instruction)` (dòng 180). **Instruction phải tự kết thúc bằng dấu chấm**, nếu không câu sẽ dính liền.
- Sau đó nối thêm `" you can see <image>."` — `conjunctions[0]` cộng `DEFAULT_IMAGE_TOKEN` (dòng 202-203).
- Hội thoại được đóng gói bằng `processor.apply_chat_template(..., add_generation_prompt=True)` (dòng 217), tức theo đúng khuôn mẫu chat của Qwen2.5-VL.

### 2.4 Đầu vào S1

```python
# internvla_n1_agent_realworld.py:146-149
processed_pixel_rgb   = np.array(Image.fromarray(self.pixel_goal_rgb).resize((224, 224))) / 255
processed_pixel_depth = np.array(Image.fromarray(self.pixel_goal_depth).resize((224, 224)))
processed_rgb         = np.array(Image.fromarray(rgb).resize((224, 224))) / 255
processed_depth       = np.array(Image.fromarray(depth).resize((224, 224)))
```

| Mục | Giá trị |
|---|---|
| Số frame | **2**: frame lúc đặt pixel goal, và frame hiện tại |
| RGB | 224 × 224, chia 255 → khoảng `[0, 1]` |
| Depth | 224 × 224, **không chia 255**; shape `(1, 2, 224, 224, 1)` |
| Đơn vị depth | **mét** |
| Ngưỡng cắt depth | **5.0 m** |

**Cạm bẫy về đơn vị depth.** Đường đi qua Habitat dùng
`preprocess_depth_image_v2(..., do_depth_scale=True, depth_scale=1000)`
(`internnav/habitat_extensions/vln/utils.py:189-196`) — **chia cho 1000** vì nguồn là ảnh PNG 16-bit milimet. Agent realworld **không chia gì cả**. Nghĩa là:

> Nếu depth của bạn đã là mét (như MuJoCo trả về) thì đưa thẳng vào. Nếu là milimet thì phải tự chia 1000. Không có chỗ nào trong code tự phát hiện, và sai đơn vị sẽ **không báo lỗi** — chỉ cho quỹ đạo sai.

Ngưỡng 5.0 m xuất hiện ở cả evaluator (`habitat_vln_evaluator.py:344, 365`) lẫn dataset huấn luyện (`internvla_n1_lerobot_dataset.py:987`), nên đây là quy ước của model chứ không phải chi tiết của evaluator.

### 2.5 Ảnh nhìn xuống (look-down)

Khi S2 trả `↓`, evaluator nghiêng camera xuống rồi gọi lại S2 **nối tiếp cùng hội thoại**. Góc cúi là **30°**: evaluator gọi `LOOKDOWN` hai lần, mỗi lần `tilt_angle = 15°`. Ảnh cúi dùng **độ phân giải đầy đủ 640×480**, không phải 384×384 (ghi nhận ở Phase 1).

---

## 3. Đầu ra

### 3.1 S2 — văn bản

Giải mã **greedy** (`do_sample=False`, dòng 224) nên **tái lập được**. `max_new_tokens=128` ở agent realworld (dòng 223) nhưng config đặt **1024** (`habitat_dual_system_cfg.py:13`) — xem mục Chưa chắc chắn.

Phân nhánh (dòng 243): nếu chuỗi trả về **chứa chữ số** thì coi là toạ độ pixel, ngược lại là hành động rời rạc.

| Văn bản | Mã hành động | Ý nghĩa trong Habitat |
|---|---|---|
| `STOP` | 0 | dừng, kết thúc episode |
| `↑` | 1 | tiến **0.25 m** |
| `←` | 2 | quay trái **15°** |
| `→` | 3 | quay phải **15°** |
| `↓` | 5 | cúi camera (không phải lệnh di chuyển) |

Bảng ánh xạ ở `habitat_vln_evaluator.py:156-160`. Model thường trả **chuỗi nhiều ký tự** như `→→→→`, nghĩa là bốn hành động liên tiếp.

### 3.2 S2 — toạ độ pixel

```python
# internvla_n1_agent_realworld.py:244-245
coord = [int(c) for c in re.findall(r'\d+', self.llm_output)]
pixel_goal = [int(coord[1]), int(coord[0])]
```

Model sinh hai số `"a b"`. Code **đảo thứ tự** khi lưu, nên biến `pixel_goal` nội bộ là `[b, a]`.

> **Đã xác minh bằng thực nghiệm ở Phase 1, không phải suy đoán.** Source không nói rõ `a` là cột hay hàng. Phase 1 chiếu ngược pixel goal ra mặt sàn rồi so với điểm cuối quỹ đạo của S1 trên 16 case:
> - diễn giải `a = cột, b = hàng` → **sai số hướng trung vị 1.9°**
> - diễn giải ngược lại → **16.7°**
>
> Kết luận: **`a` là cột (u), `b` là hàng (v)**, trên **ảnh cúi ở độ phân giải gốc**.

### 3.3 S1 — quỹ đạo

```python
# internvla_n1_agent_realworld.py:256-258
def step_s1(self, latent, rgb, depth):
    all_trajs = self.model.generate_traj(latent, rgb, depth)
```

Rồi đưa qua `traj_to_actions(trajectories, use_discrate_action=False)` (`vln_utils.py:63`):

- Đầu vào `delta_xyt`: `[B, T, 3]` = các **số gia** `(dx, dy, dθ)`.
- Hàm cộng dồn `cumsum` hai cột đầu, bắt đầu từ `(0, 0)`.
- Đầu ra: `[B, T+1, 2]` — **vị trí**, không phải số gia.
- `dθ` **không** dùng để dựng lại vị trí (xem comment ở dòng 67).

| Mục | Giá trị |
|---|---|
| Hệ quy chiếu | **gắn thân robot**, gốc tại vị trí hiện tại |
| Trục | x tiến, y trái |
| Đơn vị | **mét** |
| Số mẫu | nhiều (diffusion lấy mẫu) — Phase 1 lấy **trung bình** làm kế hoạch |
| Tính tái lập | **không** tất định; Phase 1 đo dao động khoảng **±0.1 m** giữa các lần chạy |

### 3.4 Quỹ đạo → lệnh vận tốc

Upstream có sẵn hàm này (`internvla_n1_agent_realworld.py:121-126`):

```python
def trajectory_tovw(self, trajectory, kp=1.0):
    subgoal = trajectory[-1]
    linear_vel, angular_vel = kp * np.linalg.norm(subgoal[:2]), kp * subgoal[2]
    linear_vel  = np.clip(linear_vel,  0,    0.5)
    angular_vel = np.clip(angular_vel, -0.5, 0.5)
    return linear_vel, angular_vel
```

Giới hạn **0.5 m/s** và **±0.5 rad/s** khớp đúng dải lệnh mà policy đi bộ của ta được huấn luyện (Bước 1.1). Nhưng lưu ý ràng buộc đã đo được ở P-1.1-d: **policy của ta không xoay được khi `vx < 0.3 m/s`**, trong khi hàm này có thể trả `linear_vel ≈ 0` kèm `angular_vel` lớn. Adapter ở bước sau phải xử lý chỗ này.

---

## 4. Xử lý lịch sử và nhịp gọi S2

```python
# internvla_n1_agent_realworld.py:131
if (self.episode_idx - self.last_s2_idx > self.PLAN_STEP_GAP) or look_down or no_output_flag:
```

- S2 **không chạy mỗi bước**. Nó chạy lại khi: quá `PLAN_STEP_GAP` bước kể từ lần trước, **hoặc** đang xin cúi camera, **hoặc** chưa có output nào.
- Giữa các lần đó, S1 chạy lại mỗi bước với **frame mới** nhưng **latent cũ** — tức robot bám theo một pixel goal đã đặt từ trước, cập nhật quỹ đạo theo ảnh hiện tại.
- `self.conversation_history` được **reset** mỗi khi gọi lại S2 ở chế độ không-look-down (dòng 176). Khi look-down thì **nối tiếp** hội thoại cũ, nên S2 thấy được câu trả lời `↓` của chính nó.
- `past_key_values` có lưu nhưng **đang bị comment out** khi gọi `generate` (dòng 227, 229) — tức cache không được tái sử dụng giữa các lần gọi.

---

## 5. Camera mà model kỳ vọng

| Tham số | Giá trị của InternNav | Giá trị hiện tại của ta (Bước 1.3) | Lệch |
|---|---|---|---|
| Độ phân giải | 640 × 480 | 640 × 480 | ✅ |
| FOV ngang | **79°** | **106.3°** (fovy 90° trên 4:3) | ❌ rộng hơn nhiều |
| Chiều cao camera | 1.25 m | **1.14 m** đo được | ⚠️ thấp hơn 0.11 m |
| Góc cúi | 0°, và 30° khi look-down | 0° cố định, **chưa có look-down** | ❌ thiếu |
| Depth | mét, cắt 10 m (S2) / 5 m (S1) | mét, far plane 225 m, có "không tín hiệu" | ⚠️ phải xử lý no-return |
| Gắn vào | đầu, cố định so với mặt phẳng ngang | `torso_link`, **nghiêng theo thân ±3.8°** | ⚠️ |

Đây là danh sách việc của **Bước 1.6**.

---

## 6. Cạm bẫy thực tế

1. **Instruction phải có dấu chấm cuối** — nếu không, phép `replace('<instruction>.', ...)` không khớp và prompt giữ nguyên chữ `<instruction>`.
2. **Đơn vị depth không được kiểm tra ở đâu cả.** Sai đơn vị → quỹ đạo sai, không có cảnh báo.
3. **Ba kiểu output** — adapter phải xử lý cả hành động rời rạc, yêu cầu cúi camera, và quỹ đạo.
4. **`↓` không phải lệnh di chuyển.** Nếu coi nó là hành động robot thì robot sẽ không bao giờ tới đích.
5. **S1 không tất định.** Mọi số đo lặp lại phải ghi rõ số lần lấy mẫu.
6. **Lịch sử trải đều, không phải cửa sổ trượt.** Nếu adapter tự nuôi lịch sử theo kiểu cửa sổ trượt thì đã lệch khỏi phân phối train.
7. `agent.reset()` của upstream tạo thư mục `test_data/<timestamp>` ngay trong `third_party/stage1/InternNav/`. Wrapper của ta tự xoá nếu rỗng.

---

## 7. Phần ta đã dùng lại nguyên trạng

`src/g1_vln/stage1_benchmark/internvla_n1.py` (`InternVLAN1DualSystem`) gọi lại **đúng** `step_s2` / `step_s1` / `traj_to_actions` của upstream, không sửa dòng nào trong `third_party/`. Luồng S2 → look-down → S1 sao theo `habitat_vln_evaluator.py`.

---

## 8. Chưa chắc chắn

Liệt kê thẳng những chỗ **chưa xác minh được**, để không ai nhầm chúng là đã chốt.

1. **`plan_step_gap` không có giá trị mặc định ở bất kỳ đâu trong repo.** Chỉ được đọc từ `args` (dòng 47); grep toàn repo không ra chỗ nào đặt nó. Người gọi **bắt buộc** phải tự chọn. Chưa biết giá trị nào khớp với lúc huấn luyện.
2. **`max_new_tokens` mâu thuẫn:** 128 trong agent realworld, 1024 trong config evaluator. Chưa rõ cái nào được dùng khi tạo ra số liệu trong paper.
3. **Hệ trục và dấu của quỹ đạo S1.** Phase 1 xác minh *gián tiếp* (sai số hướng trung vị 1.9° khi so với pixel goal chiếu ngược). Chưa xác minh trực tiếp bằng cách cho robot chạy theo quỹ đạo rồi đo dịch chuyển thật. **Việc này nên làm ở Bước 1.6.**
4. **`dθ` (cột thứ ba của output S1) hiện bị bỏ đi.** `traj_to_actions` chỉ dùng `dx, dy`. Chưa rõ `dθ` có phải là hướng mong muốn tại mỗi waypoint hay không; `trajectory_tovw` thì lại dùng `subgoal[2]` làm vận tốc góc, ngụ ý nó **là** một đại lượng góc, nhưng chưa rõ đơn vị (rad hay rad/s).
5. **Bước thời gian giữa các waypoint của S1** không ghi ở đâu. Không có nó thì không đổi quỹ đạo ra vận tốc một cách có cơ sở được; `trajectory_tovw` lách bằng cách dùng hệ số tỉ lệ `kp`.
6. **Góc cúi 30°** suy ra từ việc evaluator gọi `LOOKDOWN` hai lần với `tilt_angle` mặc định 15° của habitat-lab. Chưa tìm thấy chỗ nào trong repo nói thẳng con số 30°.
7. **Ảnh cúi dùng độ phân giải gốc hay 384²** — Phase 1 kết luận là độ phân giải gốc dựa trên việc toạ độ pixel trả về nằm trong dải 640×480. Chưa đối chiếu với code huấn luyện.
8. **Không rõ model có được huấn luyện với camera nghiêng theo thân robot hay không.** Dữ liệu Habitat có camera gắn cứng so với mặt phẳng ngang; G1 thật thì thân lắc khi đi.
