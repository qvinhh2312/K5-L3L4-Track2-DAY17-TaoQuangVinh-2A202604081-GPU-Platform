# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Tạo Quang Vinh
- MSSV: 2A202604081
- Lớp: L3B
- Email: 
- Link repo bài nộp: https://github.com/qvinhh2312/K5-L3L4-Track2-DAY17-TaoQuangVinh-2A202604081-GPU-Platform 
- Ngày học Day17 theo lịch lớp: Chiều 1/12/2026
- Môi trường S1 và laptop S2: S1 đo trên Colab Tesla T4 (sm_75, PyTorch 2.14.1+cu130, driver 580.82.07). S2 đo trên laptop Windows 11, 12 logical CPU, Python 3.12.5.
- Nguồn S1: số đo GPU thật của mình trên Colab Tesla T4, không dùng fixture dự phòng. Lý do: baseline và mọi lượt tối ưu phải đo trên cùng một loại GPU thì mới so sánh công bằng được; ngưỡng speed-up của lab cũng tính theo loại GPU (T4); và dùng fixture thì phần điểm script của S1 bằng 0. Laptop của mình (RTX 3050 Laptop 4 GB, sm_86, Windows) chỉ dùng cho S2 và ghi đối chiếu trong `results/local.json`.

## 2. Tóm tắt cách làm

Mình đi từ đo baseline trên Colab T4, qua profile để tìm nút thắt, rồi sang chạy song song trên laptop, policy scale và cuối cùng là thiết kế ứng dụng. Ở S1 mình làm 5 lần tối ưu (`gpu_prep`, `workers8`, `amp`, `no_item`, `infer_bs256`); mỗi lần chỉ đổi một thứ và có số đo riêng. Kết quả tốt nhất là suy luận 8987 img/s, nhanh gấp 4.93 lần baseline. `workers8` và `amp` không giúp, và mình giải thích bằng số đo của chính mình trong OPTIMISE.md. Ở S2 mình dự đoán trước, đo ma trận 12 ô, rồi đo đường scale, shard và so sánh hai policy. Ở S3 mình thiết kế hệ thống phân loại ảnh bưu kiện LogiX-VN với tầng ingest CPU và tầng classifier GPU.

Chưa hoàn thành: tốc độ train chỉ đạt 1.53 lần, thấp hơn sàn tạm 1.8 lần. Giới hạn bằng chứng: tải đỉnh 20 000 ảnh/s và năng lực 2500 ảnh/s mỗi pod ingest trong S3 là giả định của mình, chưa đo. Số đo S1 có chênh khoảng 10% giữa các phiên Colab, nên mình có chạy kiểm soát. Dự đoán S2 được lưu trước khi đo nhưng commit nằm sau khi đo (xem mục S2).

## 3. Kết quả và bằng chứng

### S1 — GPU

Dẫn đến [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md) và [s1.json](../../results/s1.json).

- Tag baseline: `baseline` (`results/s1/bench_baseline.json`, profile `results/s1/profile_baseline_summary.json`); chạy kiểm soát `baseline_ctrl` ở `results/s1/control/bench_baseline_ctrl.json`.
- Tag tối ưu: `gpu_prep`, `workers8`, `amp`, `no_item`, `infer_bs256` (`results/s1/bench_<tag>.json`; profile `profile_gpu_prep_summary.json`).
- Tag được export: `infer_bs256` -> `results/s1.json`: X = 8987.33 img/s (batch 256), p95 26.84 ms, T_cold 0.193 s.
- Kết quả: infer 4.93× so với baseline (sàn tạm 3.0×); train 1.53× (sàn tạm 1.8×, chưa đạt), loss không tệ hơn.
- Thay đổi không giúp: `workers8` và `amp`, số liệu và lý do ở OPTIMISE.md.
- Commit: gpu_prep `2171ac5`/`19953c4`, workers8 `9a26560`/`0c5bf4c`, amp `34bf5fe`/`28b2e5f`, no_item `de5accb`/`3d8251b`, infer_bs256 `782afa3`/`d13d092`, export `768588a`.

### S2 — Cụm worker

Dẫn đến [dự đoán ban đầu](../../submission/s2/predictions.yaml), [FINDINGS.md](../../submission/s2/FINDINGS.md) và [s2.json](../../results/s2.json).

- Thứ tự dự đoán/đo: `predictions.yaml` lưu lúc 00:30, matrix chạy lúc 00:35 (02/12), nhưng commit `4713acb` (04:57) nằm sau khi đo; thứ tự được chứng minh bằng `predictions_mtime` và `predictions_sha` `33be19be329c537e` trong `results/s2/matrix.json`, không phải bằng git log.
- Spawn: `lab/s2/demo_spawn.py` chạy dưới spawn (commit `2b85a77`).
- Matrix: 12/12 ô (`results/s2/matrix.json`); 6/9 dự đoán đúng, 3 ô `processes` sai.
- Scaling w1 processes: 2.657/1.683/1.249/1.218 s cho n=1/2/4/8; Amdahl s ≈ 0.3.
- Shard: 6000 key, 0 trùng, 0 thiếu, lệch 1.017 (`results/s2/shard.json`).
- Policy (seed 1420): cpu p95 chờ 215 s, vi phạm SLO 95.5%, chi phí 50178.4; queue 1 s, 0%, 460.0. Commit `b4f43ad`.

### S3 — Thiết kế scale

Dẫn đến [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md) và các manifest trong [manifests/](../../submission/s3/manifests/) (`ingest.yaml`, `gpu-classifier.yaml`, `gpu-classifier-scaling.yaml`).

- Ứng dụng: phân loại ảnh bưu kiện LogiX-VN; tám câu hỏi trả lời ở các mục 1–8 của DESIGN.md.
- Sizing: GPU 4 replica (ceil(20000/(8987.33×0.7))), ingest 12 pod; `python run.py s3 check` qua 19/19.
- Không làm bonus.

## 4. Quyết định kỹ thuật

1. **Chuyển tiền xử lý lên GPU (`gpu_prep`).** Dataset trả ảnh uint8 32×32 và phép nội suy lên 64×64, chuẩn hóa chạy trong `forward_pre_hook`, nên lượng dữ liệu chuyển sang GPU giảm 16 lần. Đây là thay đổi tác động lớn nhất tới S1.
2. **Tăng batch suy luận lên 256 (`infer_bs256`).** Mô hình tuyến tính t(B) ≈ 1.9 + 0.094·B ms cho thấy batch lớn khấu hao chi phí cố định. Con số mình có thể bảo vệ là **X = 8987 img/s ở batch 256** (đo trong `results/s1.json`, đơn vị ảnh/giây, p95 một batch 26.84 ms). Nếu giảm batch thì X giảm, và nếu SLO chặt hơn thì phải giảm timeout gom batch (hiện 20 ms) nên mỗi GPU phục vụ được ít ảnh/s hơn, dẫn tới cần nhiều replica hơn.
3. **Scale theo hàng đợi, không theo CPU (S2/S3).** Trong mô phỏng seed 1420 policy cpu giữ CPU ~15% trong khi hàng đợi lên 1773 task, p95 chờ 215 s; policy queue chỉ 1 s. Vì vậy ở S3 mình chọn `queue_depth` cho tầng ingest và `concurrency` cho tầng GPU.
4. **Tăng số pod thay vì số process trong pod.** Đường scale w1 processes cho Amdahl s ≈ 0.3 (tối đa khoảng 3.3 lần, thực đo bão hòa ~2.2 lần từ n=4), nên mình scale ngang theo pod.

## 5. Khó khăn và cách xử lý

- **Số đo Colab dao động giữa các phiên.** Cùng một mã nguồn cho chênh khoảng +10.6% ở train và −11.4% ở infer giữa hai phiên. Cách xử lý: mình chạy lại baseline (`baseline_ctrl`) và các bản lặp, lưu riêng trong `results/s1/control/` để không bị tính nhầm là run tối ưu, rồi so sánh theo cùng phiên.
- **Tag `baseline` trên Colab bị ghi đè bởi mã `gpu_prep`.** Mình không chép file đó đè lên baseline cục bộ, mà giữ baseline gốc và dùng chạy kiểm soát để đối chiếu.
- **Ban đầu mình giải thích sai nguyên nhân tăng tốc của `gpu_prep`** (cho rằng phần tính toán không đổi). Thực tế preprocess nằm trong `model(x)` nên bước forward thay đổi, và còn khác biệt giữa các phiên; mình sửa lại trong OPTIMISE.md bằng số trong file profile.
- **Dự đoán S2 sai ở 3 ô `processes`** vì mình đánh giá thấp chi phí khởi động process `spawn` trên Windows và chỉ có 16 task. Mình ghi lại mà không sửa file dự đoán.
- **Thứ tự commit S2.** Commit dự đoán nằm sau khi đo; mình ghi rõ trong FINDINGS.md và dùng mtime cùng hash trong `matrix.json` làm bằng chứng thứ tự.

## 6. Tự đánh giá

- Theo `python run.py status` 14/14 hạng mục đã có; `python run.py s3 check` qua 19/19; `python run.py grade` cho 65/67 điểm script (ước tính). Phần GPU speed-up là sàn tạm chưa hiệu chỉnh chính thức, và 33 điểm còn lại do TA chấm theo RUBRIC.md, mình chưa biết kết quả.
- Mục chưa đạt: tốc độ train 1.53 lần so với sàn tạm 1.8 lần (2/4 điểm). Mình đã thử các hướng giảm overhead (`workers8`, `amp`, `no_item`); không cái nào cho mức tăng rõ hơn nhiễu giữa các lượt lặp (`no_item` chỉ +1.4% so với nhiễu 3%), nên train chủ yếu nhờ `gpu_prep`.
- **Công cụ AI:** mình dùng Claude để hỗ trợ đọc repo, phân tích số đo và log. Các lần đo trên Colab và laptop là do mình tự chạy; mình tự đối chiếu con số trong tài liệu với file kết quả và đã yêu cầu sửa khi phát hiện sai (ví dụ thứ tự dự đoán S2, giải thích `gpu_prep`).

## 7. Tài liệu tham khảo

- Giá T4 (g4dn.xlarge, 0.526 USD/giờ on-demand, us-east-1): https://www.doit.com/compute/spot/us-east-1/g4dn.xlarge, dùng cho phần chi phí S3.
- Bảng giá GPU Google Cloud (tham khảo so sánh): https://cloud.google.com/compute/gpus-pricing
- Mã nguồn và đề bài của lab trong repo gốc (khung `lab/`, `grader/`, `RUBRIC.md`).
- Không dùng nguồn ngoài nào khác.
