## baseline
- Số đo: train 764.8 img/s (epoch 13.08 s), loss cuối 1.909; infer 1824 img/s, p50 3.45 ms, p95 4.00 ms, cold 0.279 s, agreement 1.000
- Nút thắt tôi thấy (kèm bằng chứng): **chuẩn bị dữ liệu trên CPU (data-bound), không phải GPU compute.** `ParcelImages.__getitem__` resize và normalize từng ảnh bằng PIL/torchvision, trong 1 process (`NUM_WORKERS=0`), rồi mới chuyển float32 sang GPU.
  - Infer: 2000 ảnh mất 1.096 s, nhưng `infer_step` chỉ chiếm 0.439 s (~40%). 0.657 s (~60%) nằm ngoài forward. Forward thuần đạt khoảng 4554 img/s, trong khi đo được 1824 img/s.
  - Train: chờ dữ liệu 6.15 ms/step (26%), move + compute 17.39 ms/step (74%). GPU phải đợi CPU cấp batch.
  - Nghi vấn phụ, chưa kiểm chứng: `loss.item()` mỗi step bắt CPU chờ GPU, và compute chạy fp32. Profile không tách được move và compute, nên sẽ xử lý bằng các tag sau.
  - Sửa đầu tiên: chuyển resize và normalize sang GPU (tag `gpu_prep`).
- Đối chứng cùng session Colab với `gpu_prep` (tag `baseline_ctrl`, code baseline, file `results/s1/control/bench_baseline_ctrl.json`, pipeline_sha `39106c29a962b173`, trùng với baseline gốc): train 845.7 img/s (epoch 11.82 s), loss 1.826; infer 1616.5 img/s, p50 3.96 ms, p95 4.75 ms, cold 0.291 s, agreement 1.000; `infer_step` 0.513/1.237 s (41%). GPU Colab chênh khoảng 10% giữa các session (baseline gốc đo trên VM `node_hash` fed5e10519d8; `baseline_ctrl`, `gpu_prep` và `workers8` đo trên cùng một VM, `node_hash` 42270e917100), nên mỗi tag có hai mốc so sánh: baseline gốc và baseline_ctrl. Lượt này không phải lượt tối ưu; nó nằm trong thư mục con `control/` vì `status`, `grade` và `s1 report` chỉ quét `results/s1/bench_*.json`.

## gpu_prep
- Nút thắt trước khi sửa: infer: ~60% thời gian (0.657/1.096 s) nằm ngoài infer_step; train: chờ dữ liệu 6.15 ms/step (26%). Code resize + normalize từng ảnh bằng PIL trên CPU, NUM_WORKERS=0
- Thay đổi (một thứ): bỏ PIL trong __getitem__, đưa uint8 lên GPU rồi resize + normalize trên GPU (dataset trả uint8 32×32; `preprocess` chạy trong forward_pre_hook)
- Kỳ vọng: chờ dữ liệu giảm, img/s train và infer tăng; p95 có thể tăng nhẹ do tiền xử lý nằm trong infer_step; agreement vẫn ≥ 0.98
- Số trước / sau (trước = baseline gốc / baseline_ctrl cùng session; sau = `bench_gpu_prep.json`):
  - train: 764.8 / 845.7 → 1108.0 img/s (1.45× / 1.31×); epoch 13.08 / 11.82 → 9.03 s; loss_tail_mean 1.909 / 1.826 → 1.878
  - infer: 1824.0 / 1616.5 → 4090.9 img/s (2.24× / 2.53×); p50 3.45 / 3.96 → 3.44 ms; p95 4.00 / 4.75 → 4.34 ms; cold 0.279 / 0.291 → 0.170 s; agreement 1.000 → 0.995
- Vì sao:
  - Infer: thời gian forward (`infer_step`) là 0.439 s ở baseline gốc, 0.513 s ở baseline_ctrl và 0.443 s ở gpu_prep: gần như không đổi so với baseline gốc, giảm 0.07 s so với baseline_ctrl. Tổng thời gian giảm từ 1.096 s (gốc) / 1.237 s (ctrl) xuống 0.489 s. Phần nằm ngoài forward giảm từ 0.657 s (gốc) / 0.724 s (ctrl) xuống 0.046 s, tức phần lớn mức tăng đến từ việc bỏ tiền xử lý CPU. Forward giờ chiếm 91% thời gian (trước ~40%), nên nút thắt chuyển từ CPU sang GPU. Trần forward ở batch 16 khoảng 16 / 3.44 ms ≈ 4650 img/s, đã đạt 88% (4091).
  - Train: profile gpu_prep (`results/s1/profile_gpu_prep_summary.json`) cho thấy chờ dữ liệu giảm từ 6.15 xuống 0.28 ms/step, còn move + compute tăng từ 17.39 lên 19.04 ms (+1.65 ms). Mức tăng này có hai nguyên nhân mà hai profile không tách được: (1) resize + normalize trước đây tính vào "chờ dữ liệu", nay chạy trong `forward_pre_hook`, tức nằm trong `model(x)` và được tính vào compute; (2) chênh lệch giữa hai phiên máy. Tổng bước giảm từ 23.54 xuống 19.32 ms, tức 1.22× theo profile, còn `bench` cho 1.31× (so với baseline_ctrl).
  - Giới hạn 1.35× = 1/(1−0.26) suy ra từ profile của baseline gốc, nơi chờ dữ liệu chiếm 26% bước. Mức 1.31× so với baseline_ctrl (cùng VM) nằm dưới giới hạn, khớp với lý thuyết. Mức 1.45× so với baseline gốc vượt giới hạn vì baseline gốc được đo ở phiên máy chậm hơn: cùng code gốc, train 764.8 (gốc) so với 845.7 img/s (ctrl), chênh 10.6%, và 1.31 × 1.106 ≈ 1.45. Phần vượt là do chênh lệch giữa hai phiên, không phải do thay đổi code. Phần còn lại (fp32 compute, `.item()`) chưa xử lý nên train tăng ít hơn infer.
  - Truyền dữ liệu: mỗi ảnh uint8 32×32 là 3,072 B, so với 49,152 B khi gửi float32 64×64, giảm 16 lần.
  - So với kỳ vọng: đúng ở chờ dữ liệu, img/s và agreement. Về độ trễ mỗi batch, p50 là 3.44 ms, thấp hơn cả hai mốc (3.45 ms baseline gốc, 3.96 ms baseline_ctrl). p95 là 4.34 ms, nằm giữa hai mốc (4.00 ms gốc, 4.75 ms ctrl): cao hơn baseline gốc 0.34 ms, thấp hơn baseline_ctrl 0.41 ms. Vì hai baseline lệch nhau 0.75 ms ở p95, tôi không kết luận được hướng thay đổi của p95; dự đoán "p95 tăng nhẹ" không được xác nhận cũng không bị bác bỏ.
  - Cái giá phải trả: agreement giảm 1.000 → 0.995, nhiều khả năng do nội suy bilinear trên GPU làm tròn khác PIL ở một số ảnh sát ranh giới nhãn. Vẫn trên ngưỡng 0.98.
  - Độ nhiễu giữa hai phiên, cùng code baseline: train 764.8 → 845.7 img/s (+10.6%), infer 1824.0 → 1616.5 img/s (−11.4%) (từ `bench_baseline.json` và `control/bench_baseline_ctrl.json`). Vì vậy so sánh chính dùng baseline_ctrl cùng VM; các mức tăng so với baseline gốc (1.45×, 2.24×) có lẫn chênh lệch giữa hai phiên.

## workers8
- Nút thắt trước khi sửa: sau gpu_prep, chờ dữ liệu chỉ còn 0.28 ms/step (~1.5% của 19.32 ms), nên nạp dữ liệu không còn là nút thắt; kiểm tra xem thêm worker có giúp hay làm chậm
- Thay đổi (một thứ): NUM_WORKERS 0 → 8
- Kỳ vọng: không giúp: máy chỉ có 2 vCPU, dữ liệu đã nằm trong RAM, thêm chi phí tạo process và truyền dữ liệu
- Số trước / sau (so với gpu_prep, cùng VM; sau = `bench_workers8.json`):
  - train: 1108.0 → 974.7 img/s (0.88×); epoch 9.03 → 10.26 s; loss_tail_mean 1.878 → 1.856
  - infer: 4090.9 → 1975.6 img/s (0.48×); p95 4.34 → 5.60 ms; cold 0.170 → 0.322 s; agreement 0.995 → 0.996
  - lượt lặp (`results/s1/control/bench_workers8_rep.json`, cùng cấu hình, chạy cách lượt đầu khoảng 27 s): train 1001.1 img/s (epoch 9.99 s, loss 1.857); infer 1651.9 img/s (0.40×), p50 4.62 ms, p95 7.07 ms, cold 0.497 s, agreement 0.993
- Vì sao:
  - Đối chiếu kỳ vọng: đúng. 8 worker không giúp, còn làm chậm cả train lẫn infer ở cả hai lượt đo.
  - Dữ liệu không còn là nút thắt: sau gpu_prep, chờ dữ liệu chỉ 0.28 ms/step (~1.5% bước), nên thêm worker nhiều nhất chỉ cứu được phần đó. Dataset là tensor uint8 nằm sẵn trong RAM và `__getitem__` chỉ lấy một lát cắt, nên không có gì để song song hoá; worker chỉ thêm chi phí.
  - Chi phí của 8 worker trên máy 2 vCPU, đo ở các cột: (1) cold 0.170 → 0.322 s (+0.15 s; lượt lặp 0.497 s), vì phải khởi động 8 process; (2) p95 4.34 → 5.60 ms (lượt lặp 7.07 ms) và p50 3.44 → 3.90 ms, thời gian forward `infer_step` 0.443 → 0.523 s: nhiều khả năng do 8 process tranh 2 vCPU với process chính đang phóng kernel (chưa kiểm chứng riêng); (3) phần nằm ngoài forward của infer tăng từ 0.046 s lên 0.489 s (lượt lặp 0.605 s), nhiều khả năng gồm khởi động worker và chuyển batch qua IPC.
  - Vì sao infer giảm nhiều hơn train: chi phí cố định (khởi động worker, IPC) là chi phí tuyệt đối không lớn, nhưng chia cho thời gian rất khác nhau. Train chạy 625 batch trong ~9 s, epoch chỉ tăng +1.23 s (+14%). Infer chỉ có 125 batch trong ~0.49 s, và vòng `for x, _ in loader` của bench nằm trong khoảng thời gian được đo, nên phần tăng 0.443 s bằng khoảng 91% tổng thời gian cũ. Vì dữ liệu đã nằm trong RAM, không có lợi ích nào bù lại.
  - Độ ổn định: lượt lặp tệ hơn lượt đầu ở infer (1975.6 → 1651.9 img/s, −16%; p95 5.60 → 7.07 ms; cold 0.322 → 0.497 s) dù cùng cấu hình và cùng VM. Mức chênh 16% giữa hai lượt cùng cấu hình lớn hơn mức chênh 11.4% giữa hai phiên của baseline, nên cấu hình 8 worker trên 2 vCPU kém ổn định, nhất là ở infer. Ở train, lượt lặp lại tốt hơn một chút (974.7 → 1001.1 img/s, +2.7%).
  - Mức kết luận: cả hai lượt đều thấp hơn gpu_prep, nên kết luận "không giúp" chắc chắn; độ lớn thì chỉ nêu được khoảng: train chậm 9.6–12.0%, infer chậm 2.1–2.5 lần.
  - Loss 1.878 → 1.856 / 1.857 và agreement 0.996 / 0.993: không đổi ý nghĩa, worker không ảnh hưởng tính đúng. Quyết định: hoàn nguyên `NUM_WORKERS = 0`; các tag sau so với gpu_prep.

## amp
- Nút thắt trước khi sửa: move + compute chiếm ~98.5% bước train (19.04/19.32 ms) và infer_step chiếm 91% thời gian infer, tất cả chạy fp32
- Thay đổi (một thứ): mixed precision fp16: autocast cho train (kèm GradScaler) và infer; NUM_WORKERS trả về 0 (trọng số giữ fp32, autocast ép kiểu trong mỗi lần gọi)
- Kỳ vọng: compute nhanh hơn nhờ tensor core của T4, mức tăng ở batch 16 có thể nhỏ; loss ≤ 2.196, agreement ≥ 0.98
- Số trước / sau (so với gpu_prep, cùng VM `node_hash` 42270e917100; sau = `bench_amp.json`):
  - train: 1108.0 → 1045.8 img/s (0.94×); epoch 9.03 → 9.56 s; loss_tail_mean 1.878 → 1.863
  - infer: 4090.9 → 3744.8 img/s (0.92×); p50 3.44 → 3.52 ms; p95 4.34 → 5.88 ms; cold 0.170 → 0.192 s; agreement 0.995 → 0.995
  - lượt lặp (`results/s1/control/bench_amp_rep.json`, cùng cấu hình): train 1105.5 img/s (epoch 9.05 s, loss 1.863); infer 3370.1 img/s (0.82×), p50 4.13 ms, p95 5.59 ms, cold 0.263 s, agreement 0.995
- Vì sao:
  - Đối chiếu kỳ vọng: sai về chiều. Kỳ vọng là compute nhanh hơn (tăng nhỏ); thực tế train không tăng và infer chậm đi. Hai điều kiện an toàn vẫn đạt: loss 1.863 ≤ 2.196 và agreement 0.995 ≥ 0.98.
  - Train: chưa đủ cơ sở để nói train "giảm". Hai lượt amp cho 1045.8 và 1105.5 img/s, lệch nhau 5.7%; lượt thứ hai ngang gpu_prep (1105.5 so với 1108.0, −0.2%), lượt đầu thấp hơn 5.6%. Mức giảm trung bình (~2.9%) nhỏ hơn độ lệch giữa hai lượt, nên chỉ kết luận được rằng fp16 không làm train nhanh hơn. Loss không đổi ý nghĩa.
  - Infer: chậm đi rõ hơn và cả hai lượt cùng chiều: 3744.8 và 3370.1 img/s (−8.5% và −17.6%), p95 5.88 và 5.59 ms so với 4.34 ms. Hai lượt lệch nhau 11.1%, nên độ lớn chỉ nêu được theo khoảng. Toàn bộ phần chậm nằm trong forward: `infer_step` tăng từ 0.443 s lên 0.485 s (+9.5%) và 0.537 s (+21%), còn phần ngoài forward gần như không đổi (0.046 → 0.049 / 0.056 s).
  - Vì sao fp16 không giúp ở batch 16: `infer_step` mất khoảng 3.4 ms cho 16 ảnh, và ảnh 64×64 qua ResNet-18 chỉ còn bản đồ đặc trưng 2×2 ở tầng cuối, nên mỗi kernel làm rất ít việc. Nếu forward bị giới hạn bởi thông lượng nhân fp32, chuyển sang fp16 phải làm nó nhanh hơn; nó không nhanh hơn, nên nhiều khả năng thời gian nằm ở chi phí cố định mỗi kernel (phóng kernel, các phép bộ nhớ trên tensor nhỏ) chứ không ở thông lượng tính. Tensor core chỉ có lợi khi mỗi kernel có khối lượng tính lớn. Đây là suy luận từ số đo, chưa profile riêng cho infer.
  - Chi phí thêm của autocast: nhiều khả năng autocast thêm các kernel ép kiểu (trọng số fp32 → fp16 trong mỗi lần gọi `infer_step`) và có thể thêm chuyển layout vì chưa dùng `channels_last`. Với 3.4 ms mỗi batch, mỗi kernel phụ đều lộ ra: p50 chỉ tăng 0.08 ms nhưng thời gian trung bình mỗi batch tăng 3.54 → 3.88 ms (lượt lặp 4.30 ms) và p95 tăng 1.25–1.54 ms. Chưa kiểm chứng riêng.
  - Train có thêm GradScaler (unscale, kiểm inf mỗi step). Theo mã nguồn PyTorch, `scaler.step` đọc cờ inf về CPU nên đồng bộ CPU–GPU mỗi step (chưa kiểm chứng trong repo); điều này góp phần giải thích vì sao train không nhanh hơn.
  - Ảnh hưởng đến kế hoạch: đây là thay đổi thứ hai không giúp (sau workers8). Quyết định: hoàn nguyên pipeline về code gpu_prep (`git checkout 2171ac5 -- lab/s1/pipeline.py`), nên `no_item` được so với gpu_prep, không so với amp. Nếu giữ amp thì `no_item` gần như vô hiệu, vì `scaler.step` đã đồng bộ mỗi step. Với `infer_bs256`: batch 256 làm mỗi kernel lớn hơn và chia chi phí cố định cho nhiều ảnh, nên đó cũng là điều kiện để thử lại fp16 cho infer; chỉ thử như một tag riêng sau khi có kết quả `infer_bs256`.

## no_item
- Nút thắt trước khi sửa: loss.item() mỗi step bắt CPU chờ GPU (625 lần mỗi epoch)
- Thay đổi (một thứ): giữ loss.detach() trên GPU, chuyển về CPU một lần ở cuối epoch (vẫn in mỗi 100 step)
- Kỳ vọng: train img/s tăng, infer gần như không đổi
- Số trước / sau (so với gpu_prep, cùng VM `node_hash` 42270e917100; amp đã hoàn nguyên; sau = `bench_no_item.json`):
  - train: 1108.0 → 1124.0 img/s (1.01×); epoch 9.03 → 8.90 s; loss_tail_mean 1.878 → 1.892
  - infer: 4090.9 → 4122.1 img/s (1.01×); p95 4.34 → 4.44 ms; cold 0.170 → 0.171 s; agreement 0.995 → 0.996
  - lượt lặp (`results/s1/control/bench_no_item_rep.json`, cùng cấu hình): train 1157.4 img/s (1.04×; epoch 8.64 s; loss 1.843); infer 3725.1 img/s (0.91×), p95 5.65 ms, cold 0.189 s, agreement 0.997
- Vì sao:
  - Đối chiếu kỳ vọng: đúng một phần. "Infer gần như không đổi" đúng (code infer không đổi, kết quả nằm trong nhiễu). "Train tăng" chỉ đúng về chiều: cả hai lượt đều cao hơn gpu_prep (+1.4% và +4.5%) nhưng độ lớn nằm trong nhiễu, nên không xác nhận được là có tăng.
  - Train có phân biệt được với nhiễu không: hai lượt no_item lệch nhau 3.0% (1124.0 và 1157.4). Ở workers8 và amp, hai lượt cùng cấu hình lệch 2.7% và 5.7%. Mức +1.4% nhỏ hơn hẳn nhiễu đó; +4.5% nằm trong khoảng nhiễu. Kết luận: "không đổi hoặc tăng nhẹ, tối đa vài phần trăm", không kết luận là "tăng". Loss 1.878 → 1.892 / 1.843 cũng chỉ là nhiễu huấn luyện; bỏ `.item()` không đổi phép tính.
  - Vì sao tăng ít: mỗi step train mất khoảng 14.2 ms (gpu_prep 14.44 ms, no_item 14.24 / 13.82 ms), nên mức chênh đo được chỉ 0.2–0.6 ms/step. Nếu GPU là bên bận, `loss.item()` chỉ làm CPU chờ GPU xong step; thời gian GPU bận không đổi, nên mức tiết kiệm tối đa là khoảng trống GPU rảnh sau mỗi lần đồng bộ (lúc CPU phóng kernel đầu tiên của step kế), cỡ vài trăm micro giây. Ngoài ra, nhiều khả năng mỗi step đã có một lần đồng bộ khác: dữ liệu `x.to(device)` đi từ bộ nhớ không pin, và theo tài liệu CUDA thì sao chép từ bộ nhớ pageable sẽ chờ công việc trước đó trong stream xong. Vì vậy bỏ `.item()` không loại bỏ hết đồng bộ. Chưa kiểm chứng trong repo.
  - Infer: không đổi code infer, nhưng hai lượt lệch nhau 10.7% (4122.1 và 3725.1 img/s), p95 lệch 4.44 và 5.65 ms (+27%). Thời gian forward `infer_step` là 0.439 s và 0.488 s (+11%), còn phần ngoài forward gần như không đổi (0.046 / 0.049 s), nên nhiễu nằm ở tốc độ GPU của VM chứ không ở pipeline. Đây là thước đo nhiễu trực tiếp của infer: cùng code vẫn lệch cỡ 11%.
  - Mức tối thiểu cho kết luận ở `infer_bs256`: chênh lệch img/s phải vượt khoảng 11% (nhiễu của infer, 10.7% ở đây, 11.1% ở amp, 16% ở workers8) và nhất quán ở cả hai lượt; với p95, nhiễu đã quan sát lên tới ~27% nên chỉ kết luận khi thay đổi lớn hơn rõ rệt. Nên so khoảng giá trị của hai lượt, không so một lượt đơn.
  - Quyết định: giữ thay đổi này trong pipeline (không tốn thêm gì, không đổi tính đúng: loss và agreement đều trong ngưỡng) nhưng không tính là một cải thiện đã chứng minh. `infer_bs256` so với no_item.

## infer_bs256
- Nút thắt trước khi sửa: infer đã ở mức 88% trần forward của batch 16 (3.44 ms/batch); nghi vấn batch 16 quá nhỏ để GPU chạy hết công suất, cần đo
- Thay đổi (một thứ): INFER_BATCH 16 → 256
- Kỳ vọng: infer img/s tăng rõ, p95 mỗi batch tăng
- Lưu ý khi đọc kết quả: INFER_BATCH 256 chỉ cho 8 batch (< 20), nên `bench.py` lấy p95 bằng độ trễ lớn nhất của một batch, và p95 theo batch 256 không so trực tiếp được với p95 theo batch 16; so sánh chính là img/s và thời gian tổng. Chỉ kết luận khi chênh lệch vượt nhiễu đã đo (~11% ở img/s).
- Số trước / sau: train ___ → ___ img/s; loss ___ → ___; infer ___ → ___ img/s; p95 ___ → ___ ms; cold ___ → ___ s; agreement ___ → ___ (so với no_item)
- Vì sao: (điền sau khi đo)