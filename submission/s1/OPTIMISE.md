## baseline
- Số đo: train 764.8 img/s (epoch 13.08 s), loss cuối 1.909; infer 1824 img/s, p50 3.45 ms, p95 4.00 ms, cold 0.279 s, agreement 1.000
- Nút thắt tôi thấy (kèm bằng chứng): infer_step chỉ chiếm 0.439/1.096 s (~40%); profile train: chờ dữ liệu 6.15 ms, compute 17.39 ms mỗi step

## gpu_prep
- Nút thắt trước khi sửa: infer: ~60% thời gian (0.657/1.096 s) nằm ngoài infer_step; train: chờ dữ liệu 6.15 ms/step (26%). Code resize + normalize từng ảnh bằng PIL trên CPU, NUM_WORKERS=0
- Thay đổi (một thứ): bỏ PIL trong __getitem__, đưa uint8 lên GPU rồi resize + normalize trên GPU
- Kỳ vọng: chờ dữ liệu giảm, img/s train và infer tăng; p95 có thể tăng nhẹ do tiền xử lý nằm trong infer_step; agreement vẫn ≥ 0.98
- Số trước / sau: train 764.8 → ___ img/s; loss 1.909 → ___; infer 1824 → ___ img/s; p95 4.00 → ___ ms; cold 0.279 → ___ s; agreement 1.000 → ___
- Vì sao: (điền sau khi đo)

## workers8
- Nút thắt trước khi sửa: (xác nhận bằng số của gpu_prep) kiểm tra xem nạp dữ liệu có còn là nút thắt không
- Thay đổi (một thứ): NUM_WORKERS 0 → 8
- Kỳ vọng: không giúp: máy chỉ có 2 vCPU, dữ liệu đã nằm trong RAM, thêm chi phí tạo process và truyền dữ liệu
- Số trước / sau: train ___ → ___ img/s; loss ___ → ___; infer ___ → ___ img/s; p95 ___ → ___ ms; cold ___ → ___ s; agreement ___ → ___ (so với gpu_prep)
- Vì sao: (điền sau khi đo)

## amp
- Nút thắt trước khi sửa: (xác nhận bằng số của gpu_prep) compute fp32; baseline move + compute 17.39 ms/step
- Thay đổi (một thứ): mixed precision fp16: autocast cho train (kèm GradScaler) và infer; NUM_WORKERS trả về 0
- Kỳ vọng: compute nhanh hơn nhờ tensor core của T4, mức tăng ở batch 16 có thể nhỏ; loss ≤ 2.196, agreement ≥ 0.98
- Số trước / sau: train ___ → ___ img/s; loss ___ → ___; infer ___ → ___ img/s; p95 ___ → ___ ms; cold ___ → ___ s; agreement ___ → ___ (so với gpu_prep)
- Vì sao: (điền sau khi đo)

## no_item
- Nút thắt trước khi sửa: loss.item() mỗi step bắt CPU chờ GPU (625 lần mỗi epoch)
- Thay đổi (một thứ): giữ loss.detach() trên GPU, chuyển về CPU một lần ở cuối epoch (vẫn in mỗi 100 step)
- Kỳ vọng: train img/s tăng, infer gần như không đổi
- Số trước / sau: train ___ → ___ img/s; loss ___ → ___; infer ___ → ___ img/s; p95 ___ → ___ ms; cold ___ → ___ s; agreement ___ → ___ (so với amp)
- Vì sao: (điền sau khi đo)

## infer_bs256
- Nút thắt trước khi sửa: (xác nhận bằng số của no_item) batch 16 chưa tận dụng GPU
- Thay đổi (một thứ): INFER_BATCH 16 → 256
- Kỳ vọng: infer img/s tăng rõ, p95 mỗi batch tăng
- Số trước / sau: train ___ → ___ img/s; loss ___ → ___; infer ___ → ___ img/s; p95 ___ → ___ ms; cold ___ → ___ s; agreement ___ → ___ (so với no_item)
- Vì sao: (điền sau khi đo)
