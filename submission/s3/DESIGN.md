# LogiX-VN · phân loại ảnh bưu kiện

## 1. Ứng dụng và tải
Camera trên băng chuyền của các trung tâm khai thác gửi ảnh bưu kiện (32×32, dạng uint8) để phân loại và rẽ nhánh. Mỗi ảnh là một request. Đỉnh λ = 20 000 ảnh/s, trung bình 5 000 ảnh/s (peak_to_avg = 4), SLO p95 end-to-end ≤ 200 ms. Đây là giả định của mình (~60 line × ~330 ảnh/s), không phải số đo.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào
Ở S1 mình đo bằng profile: baseline nghẽn ở tiền xử lý/chuyển dữ liệu trên CPU. Sau khi chuyển preprocess lên GPU và dùng batch 256, suy luận đạt 8987 img/s (p95 một batch 26.84 ms, khởi động lạnh 0.193 s), nên GPU không còn là nút thắt khi chỉ cần ~20 000 ảnh/s trên nhiều replica. Nút thắt mới là tầng CPU nhận và gom ảnh, và (ở S2) tín hiệu scale: CPU chỉ ~15% nhưng hàng đợi 1773 task.

## 3. Sizing
replicas_peak = ceil(λ·share / (X·ρ)), ρ = 0.7.
- GPU: ceil(20000 / (8987.33 × 0.7)) = ceil(3.18) = 4.
- Ingest CPU: ceil(20000 / (2500 × 0.7)) = ceil(11.43) = 12 (X = 2500 ảnh/s/pod là giả định chưa đo).
Little: L = λW. GPU W = 0.05 s → 1000 request đang xử lý; ingest W = 0.02 s → 400.
Mỗi GPU replica nhận ~5000 ảnh/s lúc đỉnh nên một batch 256 đầy sau ~50 ms; để không chờ lâu khi tải thấp dùng dynamic batching timeout 20 ms. 20 ms chờ + ~27 ms tính ≈ 47 ms, nằm trong SLO 200 ms.

## 4. Kiến trúc
Camera → hàng đợi `parcel-images` → ingest-preprocess (CPU, 3–12 pod) → gpu-classifier (T4, 2–4 pod, dynamic batching) → kết quả cho PLC băng chuyền. (Sơ đồ vẽ tay sẽ đính kèm nếu cần.)

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào
NVIDIA T4 (cùng loại mình đo ở S1), 1 GPU mỗi replica, dedicated. Không dùng time-slicing/MPS vì ResNet-18 batch 256 đã chiếm GPU và cần p95 ổn định; MIG không có trên T4.

## 6. Manifest (đặt trong manifests/)
- `ingest.yaml`: Deployment + ScaledObject KEDA theo độ dài hàng đợi.
- `gpu-classifier.yaml`: Deployment với `nvidia.com/gpu: 1`, readinessProbe chỉ pass khi model đã nạp.
- `gpu-classifier-scaling.yaml`: Service, PodDisruptionBudget, ScaledObject theo số request đang xử lý.

## 7. Khi nó hỏng
Bốn kịch bản (pod nhận traffic trước khi nạp model; burst làm hàng đợi dài trong khi CPU thấp; node T4 chết; gom batch làm tăng độ trễ khi tải thấp), mỗi kịch bản có cách phát hiện và xử lý trong `design.yaml`.

## 8. Chi phí và một phương án rẻ hơn
Giá T4 dùng 0.526 USD/giờ (AWS g4dn.xlarge on-demand, đã gồm VM). Cấp tĩnh theo đỉnh: 4 × 24 = 96 GPU-giờ/ngày ≈ 50.5 USD. Autoscale ≈ 60 GPU-giờ/ngày ≈ 31.6 USD, tức ~7.3e-5 USD mỗi 1000 ảnh (432 triệu ảnh/ngày), chưa tính tầng CPU. Phương án rẻ hơn: giữ 2 replica nền và dùng spot cho phần scale thêm, chấp nhận mất replica đột ngột (đã có PDB và min 2).
