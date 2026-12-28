# Stage 1 — Triển khai và benchmark VLN trên Unitree G1 (mô phỏng)

**Ngày:** 2026-10-07 · **Commit:** `d240b7d` · **Máy:** Ubuntu 24.04, RTX PRO 6000 Blackwell Max-Q (95 GiB, sm_120), 24 nhân, 249 GB RAM

---

## 1. Tóm tắt

Stage 1 đặt mục tiêu chạy ba model VLN trên cùng một robot G1 mô phỏng, đo bằng cùng một bộ chỉ số, rồi phân loại kiểu lỗi.

**Hạ tầng đã hoàn tất và được kiểm chứng.** Một policy đi bộ huấn luyện tại chỗ, bốn layout văn phòng sinh bằng script, camera RGB-D gắn trên robot, episode có ground truth từ A*, ba adapter nối ba model vào cùng một giao diện lệnh vận tốc, bộ chạy benchmark, bộ tổng hợp có khoảng tin cậy, và bộ phân loại lỗi.

**Kết quả đo được:**

| policy | SR | SPL | NE (m) | va chạm/ep | ngã | bước | inference |
|---|---|---|---|---|---|---|---|
| **oracle A\*** | **100%** | **1.000** | 0.75 | 0.6 | 0% | 1697 | – |
| InternVLA-N1 | 0% | 0.000 | 6.71 | 1.3 | 0% | 1148 | 0.507 s |
| StreamVLN | 0% | 0.000 | 5.07 | 1.8 | 0% | 794 | 0.101 s |
| TIC-VLA | 0% | 0.000 | 6.13 | 2.0 | 0% | 1440 | 1.132 s |

**Oracle đạt trần (100%, SPL 1.000)**, nghĩa là tầng đi bộ, bộ điều khiển, hình học layout, định nghĩa episode và định nghĩa chỉ số đều hoạt động đúng. Đây là điều khiến phần còn lại của bảng đọc được.

**Không model nào thành công episode nào.**

> **Cách đọc con số 0% này cho đúng.** Khi ba hệ thống độc lập cùng ra 0, giả thuyết "cả ba model đều kém" **yếu hơn** giả thuyết "có một sai lệch hệ thống ở phía tích hợp". Oracle loại trừ được tầng vật lý, nhưng **không** loại trừ được khoảng cách miền thị giác, cấu hình camera, hay chất lượng instruction. Mục 6 liệt kê bốn giả thuyết chưa kiểm chứng. **Báo cáo này không kết luận gì về năng lực của ba model.**

**Chưa đạt yêu cầu Stage 1 ở một điểm:** mới 10 episode mỗi model, yêu cầu là 30–50.

---

## 2. Phạm vi và những gì đã làm

| Yêu cầu Stage 1 | Trạng thái | Bằng chứng |
|---|---|---|
| Env InternNav, kiểm tra tương thích Blackwell | ✅ | flash-attn 2.8.3 chạy sm_120, không phải hạ cấp |
| Checkpoint InternVLA-N1, demo ra action | ✅ | 3 kiểu output đều quan sát được |
| StreamVLN env riêng + model thứ ba | ✅ | TIC-VLA; cả hai tách được khỏi Habitat/Isaac |
| 3–5 layout office MuJoCo + G1 + policy đi bộ | ✅ | 4 layout sinh từ seed |
| Adapter cho từng model | ✅ | giao diện chung, 3 adapter |
| **Mỗi model 30–50 episode**, đo SR/SPL/NE/va chạm | ⚠️ | **mới 10 episode** |
| Phân loại lỗi | ◐ | phần tự động xong; 2 nhãn thủ công chờ người điền |

Quy mô: **35 file Python / 6 468 dòng**, **1 064 dòng tài liệu**, 10 commit, 6 môi trường Python tách biệt.

---

## 3. Kiến trúc giải pháp

### 3.1 Vấn đề trung tâm: bốn môi trường Python không tương thích

Ba model VLN và simulator đòi bốn stack khác nhau, **không thể chung một tiến trình**:

| Thành phần | Python | PyTorch | Ghi chú |
|---|---|---|---|
| mjlab (simulator) | 3.13 | 2.14.0+cu130 | cần torch ≥ 2.14 |
| InternVLA-N1 | 3.10 | 2.7.1+cu128 | flash-attn 2.8.3 |
| StreamVLN | **3.9** | 2.7.1+cu128 | habitat 0.2.4 trong env |
| TIC-VLA | 3.11 | 2.8.0+cu128 | InternVL3-1B |

**Giải pháp: policy server.** Mỗi model chạy sau một socket HTTP trong env của chính nó; simulator là client. Đây cũng là cách cả hai upstream tự làm (`http_internvla_server.py`, `http_realworld_server.py`), nên không phải sáng tạo riêng.

Nguyên tắc phân chia quan trọng: **server trả output thô của model; việc đổi sang lệnh vận tốc nằm phía simulator**, vì chỉ bên đó mới biết tư thế robot.

```
┌──────────────────── envs/mjlab (py3.13) ─────────────────────┐
│  MuJoCo-Warp ── G1 29-DOF ── office MJCF ── camera RGB-D      │
│       │                                          │            │
│       │  (vx, vy, ωz) 50 Hz                      │ ảnh        │
│       ▼                                          ▼            │
│  policy đi bộ (PPO, mjlab)          ┌────────────────────┐    │
│                                      │  adapter (client)  │    │
│                                      │  output → twist    │    │
│                                      └─────────┬──────────┘    │
└────────────────────────────────────────────────┼───────────────┘
                                   HTTP, JSON + base64, localhost
          ┌──────────────────────────────────────┼──────────────────┐
          ▼                                      ▼                  ▼
┌──────────────────┐              ┌──────────────────┐   ┌──────────────────┐
│ internnav-vln    │              │ streamvln-       │   │ tic-vla          │
│ py3.10           │              │ blackwell py3.9  │   │ py3.11           │
│ InternVLA-N1     │              │ StreamVLN        │   │ TIC-VLA          │
│ :8801            │              │ :8802            │   │ :8803            │
└──────────────────┘              └──────────────────┘   └──────────────────┘
```

### 3.2 Ba model, ba kiểu output — và một giao diện chung

| | InternVLA-N1 | StreamVLN | TIC-VLA |
|---|---|---|---|
| Đầu vào | RGB **+ depth** | **chỉ RGB** | **chỉ RGB** |
| Kiểu output | **3 kiểu**: action rời rạc / xin cúi camera / pixel goal → quỹ đạo | 1 kiểu: action rời rạc | waypoint |
| Lịch sử | dựng lại prompt từ 8 mốc linspace | **KV cache**, reset mỗi 32 bước | văn bản do người gọi tự dựng |
| Token STOP | có | có | **không có** |
| Tất định | S2 có, S1 **không** | có | – |
| Nhịp gọi | mỗi 50 bước (1 s) | **mỗi bước** (cần mọi frame) | mỗi 75 bước (1,5 s) |

Giao diện chung `adapters/base.py`: nhận `Observation(rgb, depth, pose, step)` → trả `VelocityCommand(vx, vy, yaw_rate, stop)`.

**Lịch sử do adapter tự giữ**, không ép một đối tượng lịch sử chung — vì ba model xử lý lịch sử theo ba cách khác nhau, ép chung sẽ đẩy ít nhất một model ra ngoài phân phối huấn luyện.

### 3.3 Hai phép chuyển đổi, và vì sao chúng không đối xứng

**Action rời rạc → vận tốc.** Cả InternVLA lẫn StreamVLN dùng cùng ngữ nghĩa (tiến 0,25 m, quay 15°) — do **chính prompt của chúng phát biểu**. Tiến thì đơn giản: 0,25 m ở 0,5 m/s là 0,5 s.

Quay thì **không**, vì một tính chất đo được của policy đi bộ: nó **không xoay tại chỗ**. Nên một lệnh "quay 15°" phải được thực hiện bằng **cung tròn**, và adapter ghi lại quãng đường tiến mà cung đó tiêu tốn thay vì giả vờ robot đã xoay tại chỗ.

**Waypoint → vận tốc.** Pure pursuit trên đường gấp khúc. Quỹ đạo model trả về nằm trong hệ quy chiếu thân robot **tại thời điểm suy luận**, nên được neo sang hệ thế giới ngay lập tức; neo muộn sẽ làm kế hoạch xoay theo robot và đẩy nó đi vòng tròn.

### 3.4 Ranh giới dữ liệu

Thứ adapter **được** thấy: ảnh camera, và tư thế robot (proprioception — G1 thật có IMU và odometry chân).

Thứ adapter **không bao giờ** thấy: bản đồ, vị trí đích, đường A*. Những thứ đó nằm trong `benchmark/runner.py`, nơi đồng thời chấm điểm. Oracle được hiện thực **ở đó** chứ không phải như một adapter, nên ranh giới là cấu trúc chứ không phải lời hứa.

---

## 4. Cách thức triển khai

### 4.1 Policy đi bộ (tầng dùng chung)

Huấn luyện bằng mjlab, task `Mjlab-Velocity-Flat-Unitree-G1`, 4096 environment, PPO, logger tensorboard. Tốc độ **0,43 s/iteration, 229 000 env-steps/s**. Dừng ở iteration 25 533.

**Chọn checkpoint trên tập train**, không lấy bản cuối (xem 7.1).

### 4.2 Layout văn phòng

`layouts/generate_layout.py` sinh từ seed: một hành lang chính, 3–5 phòng có cửa rộng 1 m, bàn và tủ làm vật cản. Mỗi layout xuất ba thứ **từ cùng một mô tả hình học**: MJCF, bản đồ nhìn từ trên có nhãn, và `labels.json` chứa cả danh sách hộp thô — nên MJCF, bản đồ và occupancy grid không thể lệch nhau.

4 layout: hành lang 14,4–17,0 m × 2,0 m, 3–4 phòng, 6–11 vật cản.

### 4.3 Camera egocentric

Gắn vào `torso_link` qua spec editor của mjlab. **G1 của mjlab không có body `head`** — chuỗi động học kết thúc ở thân — nên camera nghiêng theo độ ngả của thân, đo được **±3,8°** khi đang đi.

Thông số khớp VLN-CE (bộ dữ liệu cả InternVLA lẫn StreamVLN huấn luyện trên): **640×480, hfov 79°, cao 1,25 m**, cộng một camera thứ hai cúi 30° cho bước look-down của InternVLA.

Depth được đối chiếu bằng **`mujoco.mj_ray`** trên model đã compile: sai số tâm ảnh tối đa 0,26 m, và hàm còn trả về tên geom bị chạm.

### 4.4 Episode và tập test đóng băng

`episodes/generate_episodes.py`: occupancy grid rasterise từ **model đã compile** (không parse XML tay), nở 0,35 m; A* 8 hướng với heuristic octile, chặn cắt góc chéo.

Cặp start/goal lấy ở khoảng 5–15 m đường đi, **loại các cặp gần như đường thẳng** (`tortuosity ≥ 1,15`) — cặp thẳng chỉ kiểm tra khả năng giữ hướng chứ không kiểm tra điều hướng.

Chia **theo layout**: seed0/seed1 train, seed2/seed3 test. 10 episode test, độ dài tối ưu 7,9–13,0 m, tortuosity 1,19–1,97.

`scripts/verify_manifest.py` so hash SHA256 và **benchmark từ chối chạy** nếu tập test đã đổi.

### 4.5 Chỉ số

- **SR** — model **chủ động báo dừng** trong bán kính 2 m quanh đích. Hết bước khi đang đứng trên đích **không** tính là thành công: instruction chưa hoàn thành.
- **SPL** — `optimal / max(actual, optimal)` khi thành công, 0 khi thất bại.
- **NE** — khoảng cách điểm cuối tới đích, tính trên mọi episode.
- **Va chạm** — **proxy**, đếm số lần đi vào vùng cách tường/nội thất dưới 0,25 m. Đếm tiếp xúc thật bị nhiễu bởi bàn chân luôn chạm sàn.
- **Độ trễ** — giây mỗi **lần gọi model**, không phải mỗi bước điều khiển.

Khoảng tin cậy bootstrap 95%, 10 000 lần lấy mẫu lại.

---

## 5. Kết quả

### 5.1 Bảng chính

Xem [results/summary.md](../results/summary.md). Mỗi dòng dùng **cùng một checkpoint locomotion** (`model_12500.pt`).

### 5.2 Episode kết thúc thế nào

| policy | stop | stuck |
|---|---|---|
| oracle | 10 | 0 |
| InternVLA-N1 | 4 | 6 |
| StreamVLN | 6 | 4 |
| TIC-VLA | 0 | 10 |

### 5.3 Phân loại lỗi

| policy | kẹt | dừng sai | va chạm nhiều | lệch tuyến |
|---|---|---|---|---|
| InternVLA-N1 | 6 | 3 | 1 | 0 |
| StreamVLN | 4 | 3 | 2 | 1 |
| TIC-VLA | 10 | 0 | 0 | 0 |

Năm nhãn quyết định được từ log. **Hai nhãn không thể**: *không hiểu instruction* và *nhận thức sai* — không dữ liệu đo nào quyết định được, phải xem video. [results/failure_labels.csv](../results/failure_labels.csv) đã sinh sẵn 30 dòng chờ điền.

### 5.4 Quan sát định tính (chưa phải kết luận)

- **TIC-VLA kẹt 10/10**, không bao giờ phát tín hiệu dừng. Nó cũng là model duy nhất **không có token STOP** — tín hiệu dừng phải suy ra từ kế hoạch.
- **InternVLA dừng sai 3 lần**, trong đó một lần báo "đã tới" khi còn cách đích **8,8 m**. Đây là lỗi khác hẳn với kẹt: model tin rằng nó đã hoàn thành.
- **StreamVLN đi ít bước nhất (794)** — dừng sớm nhất trong ba model.

### 5.5 Độ trễ suy luận

| model | mỗi lần gọi | lần gọi/episode | tổng/episode |
|---|---|---|---|
| StreamVLN | 0,101 s | ~750 | ~76 s |
| InternVLA-N1 | 0,507 s | ~60 | ~30 s |
| TIC-VLA | 1,132 s | ~40 | ~45 s |

StreamVLN nhanh nhất mỗi lần gọi nhưng **tốn nhất mỗi episode**, vì KV cache của nó đòi mọi frame.

---

## 6. Giới hạn — vì sao chưa kết luận được gì về ba model

Oracle 100% loại trừ: tầng đi bộ, bộ điều khiển, hình học layout, định nghĩa episode, định nghĩa chỉ số, trần số bước.

**Các giả thuyết, xếp theo bằng chứng hiện có:**

**(1) Trôi về phía trước do cung quay — ĐÃ ĐO, và lớn.**
Policy đi bộ **không xoay tại chỗ** (P-1.1-d), nên adapter buộc phải hiện thực lệnh "quay 15°" bằng một **cung tròn** ở 0,30–0,45 m/s. Model tưởng robot xoay tại chỗ; thực tế mỗi lệnh quay đẩy robot **tiến thêm khoảng 0,16 m** mà model không hề biết, và sai lệch này **tích luỹ** suốt episode.

| model | cung quay/ep | quãng đi do quay | % tổng quãng đường |
|---|---|---|---|
| StreamVLN | 19,7 | **3,21 m** | **50%** |
| InternVLA-N1 | 13,2 | 2,18 m | 40% |
| TIC-VLA | 0 | 0 | 0% (xuất quỹ đạo, không có action rời rạc) |

**Một nửa chuyển động của StreamVLN là trôi ngoài ý muốn.** Đây là giả thuyết mạnh nhất hiện nay, và nó là **lỗi tích hợp do giới hạn của policy đi bộ**, không phải lỗi của model.

**(2) Khoảng cách miền thị giác — ĐÃ KIỂM CHỨNG, YẾU HƠN DỰ ĐOÁN.**
Giả thuyết ban đầu: layout hộp MJCF phẳng màu, không trần, không kết cấu, quá khác quét Matterport3D mà ba model huấn luyện trên.
Phép thử: cùng StreamVLN, cùng ba instruction, hai loại ảnh — một ảnh Habitat `apartment_1` có kết cấu thật, một ảnh office MJCF của ta.

| instruction | ảnh Habitat | ảnh office MJCF |
|---|---|---|
| "Walk forward along the hallway…" | `←←←←` | **`↑↑→↑`** |
| "Turn left and go into the kitchen." | `←←←←` | `←←←←` |
| "Walk past the sofa…" | `→→→→` | `←←←←` |

Model phản ứng theo instruction trên **cả hai**, và trên ảnh của ta nó còn hợp lý hơn (nhận ra hành lang và đi thẳng). **Giả thuyết này yếu đi đáng kể** — nó chưa bị loại trừ, nhưng không còn là nghi phạm hàng đầu.

**(3) Instruction là câu sinh tự động.** Hiện vẫn là template từ nhãn (`"Walk along the corridor, then go to the manager office and stop inside it."`), chưa có người viết lại. Chúng không giống phân phối instruction của R2R/RxR.

**(4) Camera gắn thân, không gắn đầu.** Nghiêng ±3,8° theo thân khi đi. Dữ liệu Habitat có camera cố định so với mặt phẳng ngang.

**(5) Cấu hình riêng từng model chưa dò.** `plan_step_gap` của InternVLA **không có giá trị mặc định ở đâu trong repo** — tôi tự chọn 50. TIC-VLA chạy với `robot_type="wheeled robot"` trong khi G1 là robot chân. StreamVLN có mâu thuẫn thứ tự kênh màu RGB/BGR giữa hai đường chạy của upstream mà tôi chưa kiểm chứng.

**Thêm hai giới hạn thống kê:**
- **n = 10 là quá ít.** Khoảng tin cậy rộng tới mức **thứ hạng giữa ba model không phải kết luận** (NE 5,07 so với 6,71 m chồng khoảng). Chỉ khoảng cách 100 điểm tới oracle là vững.
- **Tập test chưa đóng băng thật**: instruction còn là bản nháp, nên hash sẽ đổi sau khi người viết lại.

---

## 7. Lỗi đã gặp

Phần này là giá trị lớn nhất của báo cáo. Mỗi mục là một lỗi **đã thực sự tạo ra số liệu sai hoặc suýt tạo ra**, cùng cách phát hiện.

### 7.1 Train lâu hơn làm policy đi bộ **tệ đi**

Quét oracle trên tập train qua 10 checkpoint:

| iteration | 2500 | 5000 | 7500 | 10000 | 12500 | 15000 | 17500 | 20000 | 22500 | 23450 |
|---|---|---|---|---|---|---|---|---|---|---|
| SR | 100% | 100% | 100% | 100% | **100%** | 83% | 67% | **17%** | 33% | 100% |

Hoàn toàn không đơn điệu. **Lấy checkpoint cuối cùng là một quy tắc tồi** và có thể rơi đúng vùng hỏng — 20000 chỉ đạt 17%.

*Phát hiện nhờ:* oracle cho kết quả khác nhau giữa hai lần chạy mà code không đổi.
*Xử lý:* `benchmark/select_locomotion.py` chọn trên **tập train**, tiêu chí `(SR, SPL, −va chạm, −NE)`. Chọn trên tập test sẽ là rò rỉ.

### 7.2 Server mồ côi làm hỏng số liệu trong im lặng

Server InternVLA mới không bind được cổng (`Errno 98 Address already in use`) vì còn server cũ từ lần chạy bị kill. Client gọi `/health`, **server cũ trả lời hợp lệ**, nên **6 episode đã chạy trên cấu hình cũ** (`plan_step_gap=4` thay vì 50) mà không có dấu hiệu nào.

Chỉ lộ ra vì server cũ chết giữa chừng. Nếu nó sống hết, 10 episode sai đã được công bố.

*Xử lý:* server sinh **token ngẫu nhiên**, client bắt buộc kiểm tra khớp.

### 7.3 Trần số bước tự tạo ra thất bại giả

Rút `max_steps` 3000 → 2000 cho nhanh khiến **hai episode của oracle "thất bại" khi còn cách đích 0,82 m và 1,24 m**. SR của mốc trên tụt 100% → 80% vì đúng một dòng config.

Không có oracle thì hai thất bại giả đó đã được ghi như một đặc tính của model.

*Xử lý:* trần số bước **phải được kiểm chứng bằng oracle**, ghi rõ trong config.

### 7.4 Cổng chỉ kiểm tra "không xảy ra điều xấu" luôn được thoả bởi việc không làm gì

Cổng đầu tiên của Bước 1.1 chỉ kiểm tra "robot không ngã". Checkpoint ở iteration 500 **đứng im tuyệt đối** (lệnh 0,5 m/s → đo −0,00 m/s) và cổng báo **PASSED**.

*Xử lý:* thêm kiểm tra bám lệnh và quãng đường tối thiểu. Giữ lại checkpoint đó làm **đối chứng âm**.

### 7.5 Video "có nội dung" khác với video "có thứ cần xem"

Hai lần, ở hai chỗ:
- Lần 1: mọi chỉ số PASS nhưng video là **mảng xám phẳng** — camera mặc định cách robot 3 m ngang tầm mắt, trong hành lang rộng 2 m thì nằm **trong tường**.
- Lần 2: nâng camera lên, office hiện rõ, kiểm tra "ảnh không phẳng" PASS với độ lệch chuẩn 50 — nhưng **vẫn không thấy robot**, tường 2,5 m che mất.

*Xử lý:* thêm kiểm tra **hình học** (cắt đoạn thẳng camera→robot với từng hộp tường bằng phương pháp slab), không phải heuristic trên pixel.
*Lỗi lặp lại ở Bước 1.8:* `OffscreenRenderer` dựng `MjvCamera` **trong hàm khởi tạo**, nên sửa config sau khi dựng env là vô tác dụng.

### 7.6 Ghi config sau khi dựng env là im lặng không làm gì

Event manager của mjlab giữ **bản sao riêng** của term config. Ghi `pose_range` vào `env_cfg` sau khi env tồn tại không có tác dụng, và **mọi episode xuất phát ở gốc toạ độ** thay vì điểm start.

*Xử lý:* ghi qua `env.event_manager.get_term_cfg()`, cộng một assert: robot sinh ra cách điểm start quá 0,25 m thì **dừng ngay**.

### 7.7 Ngưỡng khởi phát dáng đi, và dải chết của bộ điều khiển

Đo từ trạng thái đứng yên, kèm lệnh quay:

| lệnh vx | 0.20 | 0.30 | **0.40** | 0.50 |
|---|---|---|---|---|
| vx đạt | −0.00 | 0.06 | **0.28** | 0.40 |
| wz đạt | −0.02 | −0.16 | **−0.32** | −0.32 |

Bộ điều khiển tỉ lệ đầu tiên bóp `vx` theo sai số hướng rồi chỉ nâng sàn khi **vượt** ngưỡng — tạo ra một **dải chết** ngay dưới ngưỡng, nơi nó phát `vx=0.01, wz=-0.51` và robot **đứng im 6 giây**.

*Xử lý:* hai mức sàn (0,45 khi đứng, 0,30 khi đang đi), và mọi bước còn quãng đường đều chạy ít nhất bằng sàn.

### 7.8 Bám waypoint rời rạc là sai thuật toán cho robot không xoay tại chỗ

Bán kính quay tối thiểu là `turn_min_vx / max_yaw_rate` = 0,5 m. Dung sai waypoint 0,30 m **nhỏ hơn bán kính đó**, nên robot **lượn vòng quanh waypoint mãi mãi** — quan sát thật: dừng ở 0,35 m so với dung sai 0,30 m.

*Xử lý:* pure pursuit trên đường gấp khúc — mục tiêu luôn cách phía trước một đoạn cố định dọc đường, nên không phải thứ robot cần "chạm".
*Và:* lookahead 1,2 m **cắt góc đâm vào khung cửa**, oracle kẹt đúng ở cửa 4/5 episode. Giảm còn 0,8 m → oracle 5/5.

### 7.9 Dò chuỗi trên văn bản tự do

Adapter TIC-VLA đầu tiên dò chữ `"stop"` trong văn bản lập luận. Nó dừng ở **bước 0 của mọi episode**, vì chính instruction chứa chữ đó (*"… and stop inside it"*).

*Xử lý:* dừng = **kế hoạch không đi đâu** (`max |(x,y)| < 0,25 m`) trong 3 lần lập kế hoạch liên tiếp.

### 7.10 Ray-cast tự viết là sai công cụ

Đối chiếu depth bằng ray-cast tự viết trên danh sách hộp: khớp tới 0,002 m ở 8/10 frame, lệch 1,06 m ở 2 frame — vì danh sách hộp **không chứa** sàn lẫn thân robot, và tia lọt qua khe cửa thấy thứ nó không mô hình hoá.

*Xử lý:* `mujoco.mj_ray` trên model đã compile.

### 7.11 Cổng hiểu sai "không có tín hiệu" thành "giá trị sai"

Cổng depth đòi **mọi** pixel nằm trong [0,05, 40] m, trượt vì 15,6% pixel ở đúng **225,0077 m** — mặt phẳng cắt xa, tức pixel không chạm hình học nào. Cảm biến RGB-D thật cũng vậy khi nhìn trời.

*Xử lý:* tách `valid_depth_fraction` (chỉ tính trên pixel **có** trả về) và `no_return_fraction`.

### 7.12 Đèn chiếu thẳng xuống không làm sáng tường đứng

Ảnh egocentric đầu tiên có tường gần như đen. Thêm 8 đèn trần chiếu thẳng xuống **không cải thiện gì**: tia sáng gặp tường đứng ở góc tới sát 90°.

*Xử lý:* đèn chiếu xiên + 2 đèn directional lấp bóng. Sửa **trước** khi đóng băng tập test.

### 7.13 Huỷ action đang thực hiện dở mỗi khi có câu trả lời mới

StreamVLN được gọi mỗi bước điều khiển, và client **vứt bỏ action đang chạy** mỗi lần model trả lời mới. Một cung quay 15° cần ~25 bước; nó bị huỷ sau mỗi 4 bước. **Không cung quay nào từng hoàn thành** — robot quay vài độ rồi reset, lặp mãi.

Dấu hiệu lộ ra: `arc_turns = 0` cho một model **chỉ sinh action rời rạc**. Con số đó không thể bằng 0.

Lỗi cùng gốc: upstream đếm `step_id` theo **mỗi action**, không phải mỗi bước điều khiển, nên bộ nhớ của StreamVLN reset sau 32 bước = **0,64 giây** thay vì sau 32 action.

*Xử lý:* không bao giờ huỷ action đang bay; với model chỉ sinh action rời rạc thì **chỉ hỏi khi robot đã làm xong việc trước đó** (`call_when_idle`).
*Kết quả sau khi sửa:* cung quay 0 → **19,7/episode**, quãng đường 4,38 → 6,45 m. **SR vẫn 0%** — sửa đúng về cơ chế nhưng không đổi kết luận, và nó làm lộ ra vấn đề (1) ở trên.

### 7.14 Những lỗi nhỏ hơn nhưng cùng loại

- `np.bool_` làm `json.dumps` chết với thông báo *"Object of type bool is not JSON serializable"* — đọc như thể `bool` của Python hỏng.
- Tên camera bị thêm prefix khi Scene attach entity (`head_rgbd` → `robot/head_rgbd`).
- Đường dẫn tương đối trong `sys.path` đặt **trước** `os.chdir` thì trỏ sai sau khi chdir.
- Thông tin tìm kiếm web nói task mjlab tên `Unitree-G1-Flat`; tên thật là `Mjlab-Velocity-Flat-Unitree-G1` (cái kia là của repo khác).

---

## 8. Hiệu năng và sử dụng GPU

| num_envs | ms/bước | ms mỗi **env**-bước |
|---|---|---|
| 1 | 9,47 | 9,474 |
| 10 | 11,00 | **1,100** |
| 20 | 11,27 | 0,564 |

Mô phỏng một environment là **latency-bound, không phải GPU-bound**: lúc train, 4096 env chạy ở **4,4 µs mỗi env-bước** — tốt hơn **2 100 lần** trên mỗi env. `njmax` không ảnh hưởng (đã đo); mjlab đã dùng CUDA graph capture.

Nhưng nghẽn **khác nhau theo policy**:
- **oracle** nghẽn ở mô phỏng → gộp env, lợi **8,6×**
- **ba model** nghẽn ở inference → **chia shard**, mỗi shard một bản model; VRAM 98 GB đủ 4 bản StreamVLN hoặc 8 bản TIC-VLA

Đã thêm `--shard/--num-shards/--port-offset` vào `run_benchmark.py`.

---

## 9. Việc tiếp theo

**Chặn việc hoàn tất Stage 1:**
1. **Viết tay instruction** cho tập test (`episodes/instructions_test.yaml`), rồi đóng băng lại.
2. **Mở rộng lên 30–50 episode** mỗi model. Với sharding + batching: ~30 phút thay vì ~2,5 giờ.
3. **Điền hai nhãn thủ công** sau khi xem video (`results/failure_labels.csv`, trang xem ở `results/review.html`).

**Để kết luận được điều gì về ba model** (mục 6), theo thứ tự giá trị:

4. **Huấn luyện lại policy đi bộ có xoay tại chỗ.** Đây là việc đáng làm nhất. Hiện 40–50% chuyển động của hai model là trôi ngoài ý muốn do cung quay. Cần sửa phân phối lệnh lúc train (thêm tỉ lệ `vx ≈ 0, |wz|` lớn), ước tính ~1 giờ train. Mọi thứ khác đều bị nhiễu bởi vấn đề này.
5. Chạy một **đối chứng dương**: instruction cực đơn giản ("đi thẳng tới cuối hành lang") trong cảnh cực đơn giản. Nếu vẫn 0% thì vấn đề ở tích hợp chứ không phải ở model.
6. Dò `plan_step_gap` của InternVLA; thử các giá trị `robot_type` của TIC-VLA; kiểm chứng thứ tự kênh màu của StreamVLN.
7. Thêm trần và kết cấu bề mặt vào layout — vẫn đáng làm, nhưng xếp sau vì phép thử ở mục 6(2) cho thấy nó không phải nghi phạm hàng đầu.

**Nợ kỹ thuật đã ghi nhận:**
7. Backfill provenance cho script Phase 1 cũ.
8. Policy đi bộ không xoay tại chỗ — ảnh hưởng trực tiếp tới cách adapter hiện thực lệnh "rẽ trái".

---

## 10. Tái lập

```bash
# cổng GPU
envs/vln-base/bin/python scripts/check_gpu.py --seed 0

# layout
envs/vln-base/bin/python layouts/generate_layout.py

# episode + đóng băng
envs/vln-base/bin/python episodes/generate_episodes.py --freeze
envs/vln-base/bin/python scripts/verify_manifest.py

# chọn checkpoint locomotion (tập train)
envs/mjlab/bin/python benchmark/select_locomotion.py

# benchmark
for m in oracle internvla streamvln ticvla; do
  envs/mjlab/bin/python benchmark/run_benchmark.py --model $m --seed 0
done
envs/vln-base/bin/python benchmark/aggregate.py
envs/vln-base/bin/python benchmark/classify_failures.py
envs/vln-base/bin/python scripts/make_review.py
```

Mọi kết quả ghi kèm commit hash, seed, `argv`, env prefix và bản sao nguyên bytes của config (`src/g1_vln/common/provenance.py`).

**Tài liệu liên quan:** [NOTES.md](NOTES.md) (nhật ký quyết định đầy đủ) · [internvla_io.md](internvla_io.md) · [streamvln_io.md](streamvln_io.md) · [ticvla_io.md](ticvla_io.md) · [architecture.md](architecture.md)
