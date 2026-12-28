# StreamVLN — hợp đồng vào/ra

Cùng khuôn với [internvla_io.md](internvla_io.md): mọi con số **đọc trực tiếp từ source**, kèm file và số dòng. Chỗ chưa chắc nằm ở mục [Chưa chắc chắn](#8-chưa-chắc-chắn).

| | |
|---|---|
| Repo | `third_party/stage1/StreamVLN` @ `e48f6ff7` (2025-11-02) |
| Checkpoint | `data/raw/stage1/streamvln` (15 GB) |
| Env | `stage1/envs/streamvln-blackwell` — py 3.9.23, torch 2.7.1+cu128, transformers 4.45.1, **flash-attn 2.8.3** |
| File chính | `streamvln/streamvln_agent.py`, `streamvln/http_realworld_server.py` |
| Backbone | `llava` + Qwen2, vision tower `google/siglip-so400m-patch14-384` |

---

## 1. Câu hỏi quan trọng nhất: có tách được khỏi Habitat không?

**Có, tách hoàn toàn.** Ba bằng chứng độc lập:

**1. `streamvln_agent.py` không import habitat ở bất kỳ đâu.** Toàn bộ import ở đầu file (dòng 1-28) là torch, transformers, numpy, PIL, omegaconf, quaternion, `depth_camera_filtering`, và các module nội bộ của chính repo. Habitat chỉ xuất hiện ở 5 file, không file nào nằm trên đường suy luận:

```
streamvln/streamvln_eval.py                  ← evaluator Habitat
streamvln/streamvln_dagger.py                ← thu thập dữ liệu
streamvln/streamvln_trajectory_generation.py ← sinh quỹ đạo
streamvln/habitat_extensions/maps.py
streamvln/habitat_extensions/measures.py
```

**2. Repo có sẵn đường chạy chính thức không-Habitat:** `streamvln/http_realworld_server.py` — một server Flask nhận ảnh JPEG qua HTTP, gọi đúng `VLNEvaluator.step()` và trả về chuỗi action. Nó được viết cho robot thật (Unitree Go2, xem `realworld/go2_vln_client.py`).

**3. Chữ ký `step()` chỉ cần RGB:**

```python
# streamvln_agent.py:169
def step(self, idx, rgb, instruction_text='', run_model=False):
    # Step 0. Fake some unused observation
    # Currently the model does not use voxel pooling. So we only use the rgb
    camera_pose = np.eye(4)
    depth = np.zeros((rgb.shape[0], rgb.shape[1], 1))
```

Depth và pose **do chính upstream làm giả**, kèm comment giải thích rằng bản phát hành này không dùng voxel pooling. Chúng vẫn được xếp vào tensor đầu vào để giữ nguyên chữ ký của model, nhưng **không mang thông tin**.

> **Hệ quả cho dự án:** StreamVLN **chỉ dùng RGB**. Camera depth ở Bước 1.3 không cần cho model này. Nhưng đừng kết luận là model "không cần depth" về mặt nguyên lý — chỉ là bản checkpoint này không dùng.

Ta đã kiểm chứng bằng `stage1/scripts/run_streamvln_sample_inference.py`: chạy trên **một file JPEG rời**, không có Habitat, không có simulator.

---

## 2. Đầu vào

### 2.1 Ảnh

| Mục | Giá trị | Nguồn |
|---|---|---|
| Kênh | **RGB, không depth** | `streamvln_agent.py:171-174` |
| Tiền xử lý | `model.get_vision_tower().image_processor.preprocess(...)` | `streamvln_agent.py:178` |
| Vision tower | `google/siglip-so400m-patch14-384` | `config.json: mm_vision_tower` |
| Độ phân giải cơ sở | **384 × 384** | tên của siglip |
| Chế độ tỷ lệ | `anyres_max_9` (kiểu LLaVA-NeXT, tối đa 9 ô) | `config.json: image_aspect_ratio` |
| Ảnh ta đưa vào lúc test | 480 × 640 (RGB uint8) | log demo |

Khác với InternVLA-N1 (ép cứng 384×384), StreamVLN dùng **image processor của chính checkpoint**, nên tỷ lệ khung hình được xử lý theo cơ chế anyres. Không cần tự resize.

**Lưu ý thứ tự kênh.** `http_realworld_server.py:71` làm `np.asarray(image)[...,::-1]` — **đảo RGB thành BGR** trước khi gọi `step()`, rồi bên trong `step()` lại `Image.fromarray(rgb).convert('RGB')`. Xem mục Chưa chắc chắn.

### 2.2 Prompt

Nguyên văn (`streamvln_agent.py:49`):

```
<video>
You are an autonomous navigation assistant. Your task is to <instruction>. Devise an action sequence to follow the instruction using the four actions: TURN LEFT (←) or TURN RIGHT (→) by 15 degrees, MOVE FORWARD (↑) by 25 centimeters, or STOP.
```

Xử lý trước khi dùng (dòng 198-203):
1. Một phép `replace(' Where should you go next to stay on track?', ...)` — **không khớp gì cả**, vì chuỗi đó không có trong prompt này. Đây là tàn dư copy từ InternVLA; vô hại nhưng dễ gây nhầm khi đọc code.
2. Nếu `step_id != 0`: nối thêm `' You have visited these areas <memory>.'`
3. Xoá `'<video>\n'`.
4. `replace('<instruction>.', instruction_text)` — **instruction phải tự kết thúc bằng dấu chấm**, y như InternVLA.
5. Nối `'you can see <image>'` (`conjunctions[0]`).

**Điểm đáng chú ý:** prompt **tự nói ra ngữ nghĩa hành động** — 15 độ và 25 cm. Đây là hợp đồng do chính model phát biểu, không phải quy ước bên ngoài.

### 2.3 Lịch sử và bộ nhớ

StreamVLN là model **streaming**, khác hẳn InternVLA-N1:

```python
# streamvln_agent.py:239-241
outputs = self.model.generate(..., use_cache=True, past_key_values=self.past_key_values)
...
self.past_key_values = outputs.past_key_values
```

- **KV cache được giữ và tái sử dụng** giữa các bước. (InternVLA-N1 có `past_key_values` nhưng đã bị comment out khi gọi `generate` — xem `internvla_io.md` mục 4.)
- Cứ `num_frames` bước thì **reset bộ nhớ**: `model.reset_for_env(idx)`, xoá `output_ids`, `past_key_values`, `time_ids` (dòng 192-198).
- Khi `step_id % num_frames == 0` và khác 0, chèn thêm các frame lịch sử:

```python
# streamvln_agent.py:228-231
if self.num_history is None:
    history_ids = slice(0, self.time_ids[0], self.num_future_steps)
else:
    history_ids = slice(0, self.time_ids[0], (self.time_ids[0] // self.num_history))
```

tức lấy mẫu **thưa đều** trên các frame đã qua — cùng tinh thần với InternVLA, khác cách tính.

- Token `<memory>` được thêm vào tokenizer (dòng 46) và chèn vào prompt từ bước thứ hai trở đi.

### 2.4 Nhịp gọi model

```python
# http_realworld_server.py:94-101
for i in range(4):
    return_action, generate_time, return_llm_output = evaluator.step(
        0, image, instruction, run_model=(evaluator.step_id % 4 == 0))
    evaluator.step_id += 1
```

Model **chỉ chạy 1 lần mỗi 4 bước**, và mỗi lần trả về `num_future_steps = 4` hành động. Ba bước còn lại chỉ đẩy ảnh vào bộ đệm (`run_model=False` → trả `None, 0, None` ở dòng 198).

### 2.5 Tham số, và chỗ chúng mâu thuẫn

| Tham số | `streamvln_agent.py` `__main__` | `streamvln/args.py` (train) |
|---|---|---|
| `num_frames` | 32 | 32 |
| `num_future_steps` | **4** | **1** |
| `num_history` | **8** | **None** |

Ta dùng bộ **inference**: `num_frames=32, num_future_steps=4, num_history=8`.

---

## 3. Đầu ra

Giải mã **greedy** (`do_sample=False, num_beams=1`, dòng 239) → **tái lập được**, khác với S1 của InternVLA-N1.

`parse_actions` (dòng 101-107) quét văn bản tìm các ký hiệu:

| Ký hiệu | Mã | Ngữ nghĩa (do chính prompt phát biểu) |
|---|---|---|
| `STOP` | 0 | dừng |
| `↑` | 1 | tiến **25 cm** |
| `←` | 2 | quay trái **15°** |
| `→` | 3 | quay phải **15°** |

- Model thường trả chuỗi nhiều ký hiệu, ví dụ `→→→→` → `[3, 3, 3, 3]`.
- Nếu không khớp ký hiệu nào, `action_seq = [0]` tức **STOP** (dòng 255-256). Đây là mặc định **an toàn nhưng gây hiểu nhầm**: một lần sinh hỏng sẽ bị ghi nhận như một quyết định dừng.
- **Không có action nhìn xuống**, không có waypoint, không có quỹ đạo. Không gian hành động **đơn giản hơn hẳn** InternVLA-N1.

---

## 4. Bằng chứng đã chạy được

`stage1/results/streamvln/last_sample_inference.json`, chạy hôm nay trên một ảnh JPEG rời:

| | SDPA | flash-attention-2 |
|---|---|---|
| Output | `→→→→` → `[3,3,3,3]` | `→→→→` → `[3,3,3,3]` |
| `generate` | 0.794 s | 0.763 s |
| Nạp model | 7.72 s | 2.63 s |
| Cảnh báo sliding-window | **có** | **không** |

**Đã cài flash-attn 2.8.3 cho env này hôm nay** (wheel `cp39` `cxx11abiTRUE` cho torch 2.7, kernel bf16 chạy trên sm_120). Trước đó env chỉ có SDPA và transformers cảnh báo:

> `Sliding Window Attention is enabled but not implemented for 'sdpa'; unexpected results may be encountered.`

`config.json` đặt `sliding_window = 131072`. Trên một frame đơn lẻ, SDPA và FA2 cho **cùng** output, nhưng trên episode dài có dùng KV cache thì chưa kiểm chứng — nên dùng FA2 để khỏi phải tranh luận.

---

## 5. So sánh với InternVLA-N1

| | InternVLA-N1 DualVLN | StreamVLN |
|---|---|---|
| Đầu vào | RGB **+ depth** (S1) | **chỉ RGB** |
| Kiểu đầu ra | 3 kiểu (rời rạc / xin cúi / pixel goal→quỹ đạo) | **1 kiểu**: action rời rạc |
| Tiến/quay | 0.25 m / 15° | 0.25 m / 15° (**giống hệt**) |
| Lịch sử | linspace 8 mốc, dựng lại prompt mỗi lần | KV cache streaming, reset mỗi 32 bước |
| KV cache | **không** dùng (bị comment out) | **có** dùng |
| Tất định | S2 có, S1 **không** | **có** |
| Nhịp gọi | `plan_step_gap` (không có mặc định) | 1 lần / 4 bước, trả 4 action |
| Cần depth đúng đơn vị | **có**, và không ai kiểm tra | không |

Ngữ nghĩa hành động rời rạc **trùng nhau** (0.25 m, 15°), nên adapter ở Bước 1.7 dùng chung được phần chuyển đổi action rời rạc → lệnh vận tốc.

---

## 6. Camera mà model kỳ vọng

Checkpoint tên `..._r2r_rxr_envdrop_scalevln_real_world`, tức huấn luyện trên R2R/RxR (VLN-CE, camera Habitat 640×480 hfov 79°) cộng dữ liệu thật. Không có file config nào trong repo ghi FOV cho đường chạy thật — xem Chưa chắc chắn.

| Tham số | Của ta hiện tại (Bước 1.3) | Nhận xét |
|---|---|---|
| Độ phân giải | 640 × 480 | khớp VLN-CE |
| FOV ngang | 106.3° | **rộng hơn** 79° của VLN-CE |
| Depth | có | **không dùng** |
| Chiều cao | 1.14 m | VLN-CE dùng 1.25 m |

---

## 7. Cạm bẫy thực tế

1. **Instruction phải kết thúc bằng dấu chấm** (giống InternVLA).
2. **`run_model` phải theo đúng nhịp.** Gọi `step()` với `run_model=True` mỗi bước là sai cách dùng và sẽ phá nhịp reset bộ nhớ.
3. **`step_id` do người gọi tự tăng.** `step()` **không** tự tăng (server tự làm ở dòng 109). Quên tăng thì bộ nhớ không bao giờ reset.
4. **Sinh hỏng bị quy thành STOP.** Phải phân biệt "model quyết định dừng" với "không parse được action" khi phân loại lỗi ở Bước 1.9.
5. **Dùng flash-attention-2**, đừng dùng SDPA, vì sliding window.
6. **`reset_memory()` phải được gọi khi bắt đầu episode mới**, nếu không bộ nhớ của episode trước rò sang.

---

## 8. Chưa chắc chắn

1. **Thứ tự kênh màu.** `http_realworld_server.py:71` đảo RGB→BGR (`[...,::-1]`) trước khi gọi `step()`, trong khi `streamvln_eval.py` (đường Habitat) đưa vào RGB thường. Chưa xác định được bên nào đúng với lúc huấn luyện. Script của ta hiện đưa **RGB**. **Cần kiểm chứng ở Bước 1.7** bằng cách chạy cùng một ảnh ở cả hai thứ tự và so output.
2. **FOV/chiều cao camera cho đường chạy thật** không ghi ở đâu trong repo.
3. **`intrinsic_matrix` lấy từ `sim_sensors_config["camera_intrinsic"]`** và vẫn được xếp vào tensor đầu vào dù model "không dùng voxel pooling". Chưa chắc nó hoàn toàn vô hại hay có ảnh hưởng gián tiếp.
4. **`num_future_steps` 4 hay 1.** Bộ inference dùng 4; args huấn luyện mặc định 1. Chưa rõ số liệu trong paper dùng cái nào.
5. **Hành vi khi episode dài hơn `num_frames=32` bước** mới chỉ đọc hiểu qua code, **chưa chạy thật**. Cơ chế reset bộ nhớ + chèn frame lịch sử là phần phức tạp nhất và chưa được kiểm chứng trên episode thật.
6. **Ảnh hưởng thật của SDPA so với FA2 trên episode dài** chưa đo; mới chỉ so trên một frame.
