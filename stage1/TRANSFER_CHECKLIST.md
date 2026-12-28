# Checklist chuyển môi trường Stage 1 sang máy có GPU

Ngày rà soát: 2026-10-03. Đây là checklist cho máy đích Linux x86_64; không chép nguyên Conda environment từ máy này sang máy khác vì binary package, CUDA và đường dẫn thường không portable.

## Đã có trong workspace hiện tại

- Checkpoint/model assets: `data/raw/stage1/internvla_n1_dualvln/`, `streamvln/`, `tic_vla_release/`, `internvl3_1b/` (lần rà soát khoảng 98 GB tổng cộng).
- VLN-CE episodes R2R/RxR: `data/raw/stage1/eval/datasets/` (khoảng 349 MB).
- Habitat test scenes: `data/raw/stage1/eval/scene_datasets/habitat-test-scenes/` (khoảng 107 MB; 3 scene để smoke test Habitat).
- Source repositories: `third_party/stage1/`.
- Có `/home/ubuntu/isaacsim/python.sh` trên máy hiện tại; bộ cài ZIP 8.2 GB còn trong `data/raw/stage1/eval/_downloads/`.
- **Chưa có scene MP3D đầy đủ**. R2R/RxR episode files có rồi, nhưng episode VLN-CE gốc tham chiếu scene Matterport; thiếu scene thì không chạy reproduction đầy đủ được.

## Cần cho StreamVLN trên máy đích

1. Máy đích cần Ubuntu/Linux x86_64, NVIDIA GPU tương thích, driver NVIDIA hoạt động, đủ dung lượng đĩa. Kiểm tra trên chính máy đích bằng `nvidia-smi` và `torch.cuda.is_available()` trong environment chạy model.
2. Tạo environment mới theo `third_party/stage1/StreamVLN/requirements.txt`; repo pin các gói chính gồm Python 3.9 (README), `torch==2.1.2`, `torchvision==0.16.2`, `transformers==4.45.1`, `decord==0.6.0`, `peft==0.5.0`, cùng các dependency khác. Làm theo README upstream nếu chọn phiên bản khác.
3. Cài Habitat-Sim 0.2.4 và Habitat-Lab v0.2.4 như trong `stage1/UPSTREAM_SETUP.md`; kiểm tra phiên bản simulator phải khớp môi trường, đừng lấy riêng một thư mục `site-packages` từ máy này.
4. Chép checkpoint StreamVLN và các model phụ thuộc từ `data/raw/stage1/streamvln/` theo cấu hình upstream. Giữ nguyên cây thư mục, tránh giải nén lồng thêm một cấp.
5. Chép R2R/RxR nếu chạy benchmark tương ứng. Scene MP3D chỉ cần nếu chạy các episode gốc trỏ tới MP3D.

`streamvln` hiện có trong Conda trên máy này là Python 3.9.23, PyTorch 2.7.1+cu128; `transformers`, `decord`, `peft` chưa import được. Kiểm tra CUDA trong phiên này không ổn định: một lần trả về khả dụng, lần gần nhất không tìm thấy GPU (`device_count=0`). Một lệnh `nvidia-smi` cũng không kết nối được driver trong phiên rà soát; các kết quả này chưa chứng minh driver vật lý trên host bị hỏng. Đây chưa phải môi trường StreamVLN sẵn sàng theo dependency pin trong README. Không nên mang nguyên environment này đi làm bản chạy.

## NVIDIA driver và tải offline

- Driver là thành phần hệ thống cài trên máy đích, **không chép driver trong folder dự án**. CUDA runtime đi kèm một số PyTorch wheels không thay thế NVIDIA kernel driver. Chỉ cài/cập nhật driver nếu kiểm tra trên máy đích xác nhận driver không hoạt động hoặc không tương thích.
- Nếu máy đích có Internet: cài driver tương thích với GPU/Ubuntu trên máy đó, sau đó tạo environment và cài dependencies tại chỗ.
- Nếu phải chuẩn bị offline: tải gói driver đúng model GPU và phiên bản Ubuntu/kernel của máy đích; tải wheel/conda packages đúng Linux x86_64, Python 3.9, phiên bản PyTorch/CUDA đã chọn. Mang cả dependency wheels/cache, không chỉ một vài wheel rời. Cài driver và env trên máy đích, rồi xác minh `nvidia-smi`, `torch.cuda.is_available()`, và import các module.
- Cần copy từ workspace sang ổ chuyển: checkpoint folder cần dùng, `third_party/stage1/StreamVLN/`, `third_party/stage1/habitat-lab-v0.2.4/`, `data/raw/stage1/eval/datasets/`, và scene folder cần dùng. Không cần mang `stage1/.venv-download` để chạy StreamVLN.
- Trước khi tháo ổ, so sánh tổng dung lượng và tạo manifest checksum (ví dụ SHA-256) cho các file model lớn để phát hiện copy thiếu/hỏng.

## Scene thay thế Matterport3D

- Dùng ngay Habitat test scenes đã có để kiểm tra Habitat-Sim/renderer và smoke test kỹ thuật. Bộ này không thay thế benchmark VLN-CE R2R/RxR.
- Có thể dùng ReplicaCAD chính thức của AI Habitat để thử scene Habitat khác; bộ interactive khoảng 140 MB, baked-lighting khoảng 480 MB theo tài liệu AI Habitat. Tuy nhiên ReplicaCAD **không phải MP3D**, và episode/config/scene ID của R2R/RxR không tự tương thích. Muốn đánh giá trên đó cần tạo episode và protocol riêng rồi ghi rõ là benchmark nội bộ/custom.
- Các mirror Hugging Face/GitHub chứa MP3D meshes hoặc ảnh render từ MP3D không xóa điều khoản Matterport. Ví dụ một dataset ảnh public trên Hugging Face ghi rõ license Matterport, yêu cầu chấp nhận điều khoản và giới hạn academic/non-commercial. Không tải mirror để né điều kiện truy cập hoặc tái phân phối.
- Nếu cần reproduce VLN-CE R2R/RxR nguyên bản, dùng nguồn MP3D chính thức và tuân thủ Terms of Use. Tài liệu Habitat-Sim ghi MP3D Habitat scenes khoảng 15 GB archive size.

## TIC-VLA / Isaac Sim

Chỉ cần mục này nếu chạy TIC-VLA DynaNav/testing. Isaac Sim là cài đặt hệ thống lớn, có thể phụ thuộc driver/GPU và cấu hình host. Không cần mang Isaac Sim chỉ để chạy StreamVLN. Kiểm tra giấy phép/điều kiện NVIDIA và cài đặt tương thích trên máy đích; không giả sử copy thư mục cài Isaac giữa hai máy là chạy được.

## Nguồn chính thức

- [StreamVLN README](https://github.com/InternRobotics/StreamVLN)
- [Habitat-Sim datasets and download instructions](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md)
- [AI Habitat ReplicaCAD](https://aihabitat.org/datasets/replica_cad/)
- [Matterport3D Terms/access](https://niessner.github.io/Matterport/)
- [Matterport-derived Hugging Face example and its licensing notice](https://huggingface.co/datasets/Aasdfip/continuous-habitat-web-demo-images)
