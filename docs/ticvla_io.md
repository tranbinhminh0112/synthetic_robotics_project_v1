# TIC-VLA — hợp đồng vào/ra

Model thứ ba, chốt ở Bước 1.6. Cùng khuôn với [internvla_io.md](internvla_io.md) và [streamvln_io.md](streamvln_io.md).

| | |
|---|---|
| Repo | `third_party/stage1/TIC-VLA` @ `9fa6f8b6` (2026-07-09), https://github.com/ucla-mobility/TIC-VLA |
| Checkpoint | `data/raw/stage1/tic_vla_release/TIC-VLA-model.ckpt` |
| Base model | InternVL3-1B (`data/raw/stage1/internvl3_1b`), tổng 948 M tham số |
| Env | miniforge `tic-vla`, torch 2.8.0+cu128 |
| Package | `DynaNav/ticvla` |

## 1. Có cần Isaac Sim không?

**Không.** Suy luận chạy độc lập: `TICVLA(model_path=...).predict(...)`. Lỗi segfault từng gặp nằm ở **Isaac Sim RTX renderer** khi chạy benchmark DynaNav gốc; ta dùng mjlab nên không chạm tới. Đã xác nhận bằng `stage1/scripts/run_ticvla_sample_inference.py` chạy trên một ảnh JPEG rời.

## 2. Đầu vào

```python
model.predict(image_paths=[str(path)],      # ĐƯỜNG DẪN FILE, không phải mảng
              instruction=...,
              robot_state=torch.zeros(6),   # [vx, vy, vz, yaw_speed, dx, dy]
              current_step=int,
              time_delay=float,
              previous_waypoints_text=str,
              robot_type="wheeled robot")
```

- **`image_paths` nhận đường dẫn**, nên adapter phải ghi mỗi frame ra file tạm.
- **Chỉ RGB.** Không dùng depth.
- `previous_waypoints_text` là bộ nhớ dạng văn bản do người gọi tự dựng; không có KV cache nội bộ giữa các bước.
- `robot_type` là chuỗi tự do; giá trị đã dùng là `"wheeled robot"` — **G1 là robot chân**, xem Chưa chắc chắn.

## 3. Đầu ra

Hai thứ cùng lúc:

**(a) Văn bản** dạng `<think>…lập luận…</think><answer>(x,y,θ), (x,y,θ), (x,y,θ)</answer>`.

Ngữ nghĩa do **chính prompt của model phát biểu** (trích từ log):

> *"predict future target waypoints for the next 3s, 6s, and 9s in format: (x, y, theta). Each waypoint represents the cumulative offset from the current position (total displacement over 3s, 6s, or 9s), where x is positive for forward, y is positive for left, and theta is the heading angle in radians."*

Nên: **3 waypoint, hệ quy chiếu thân robot, đơn vị mét, mốc thời gian 3/6/9 s, offset tích luỹ.**

**(b) Tensor action-expert** shape `[1, 30, 2]`.

**Hai nguồn này không thay thế cho nhau.** Trên ảnh mẫu, waypoint văn bản là `(-0.15,-0.30), (-0.59,-0.77), (-1.40,-1.69)` trong khi action-expert dao động quanh `±0.1` — **lệch hai bậc độ lớn**. Adapter dùng **waypoint văn bản**, vì đó là nguồn duy nhất có hợp đồng được phát biểu rõ ràng; action-expert vẫn được ghi lại trong `info` để đối chiếu.

## 4. Tín hiệu dừng

Model **không có token STOP**. Adapter suy ra dừng khi **kế hoạch không đi đâu cả**: `max |(x,y)| < 0.25 m` trong **3 lần lập kế hoạch liên tiếp**.

> Phiên bản đầu của adapter dò chữ `"stop"` trong văn bản lập luận. Nó **dừng ngay ở bước 0 của mọi episode**, vì chính instruction chứa chữ "stop" ("… and stop inside it"). Đây là lỗi điển hình của việc dò chuỗi trên văn bản tự do.

## 5. Nhịp và chi phí

| | |
|---|---|
| Latency | **1.6 – 2.0 s** mỗi lần gọi (chậm nhất trong ba model) |
| Nhịp lập kế hoạch | mỗi **75 bước điều khiển = 1.5 s** mô phỏng |
| Lý do | kế hoạch trải 9 s; gọi mỗi 4 bước (0.08 s) sẽ tốn 25 phút cho một episode 60 s |

## 6. Chưa chắc chắn

1. **`robot_type="wheeled robot"`.** Model được huấn luyện cho robot bánh xe. Chưa biết có giá trị nào hợp hơn cho robot chân, và chưa thử các giá trị khác.
2. **Quan hệ giữa waypoint văn bản và tensor action-expert.** Lệch hai bậc độ lớn; chưa rõ tensor là đơn vị khác, hệ quy chiếu khác, hay cần hậu xử lý.
3. **`θ` của waypoint văn bản hiện bị bỏ qua** — adapter chỉ dùng `(x, y)`. Prompt nói đó là "heading angle in radians" nhưng chưa rõ là hướng tuyệt đối hay tương đối.
4. **`previous_waypoints_text` nên chứa gì.** Adapter tự dựng theo mẫu của script mẫu; chưa biết định dạng nào khớp với lúc huấn luyện.
5. **`time_delay`** hiện luôn truyền 0.0. Tên gợi ý model có mô hình hoá độ trễ suy luận, nhưng chưa rõ đơn vị và ảnh hưởng.
6. **Camera** không có thông số công bố.
