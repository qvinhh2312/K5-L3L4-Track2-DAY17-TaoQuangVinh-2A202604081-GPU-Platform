# FINDINGS · Section 2

Máy: Windows 11, 12 logical CPU, Python 3.12.5, n = 8 worker. Trình tự thật: `predictions.yaml` được lưu lúc 00:30 (02/12, GMT+7), matrix chạy lúc 00:35 (chỉ chạy một lần, cách nhau khoảng 4,5 phút theo `predictions_mtime` và `time` trong `results/s2/matrix.json`). Commit `4713acb` chỉ được tạo lúc 04:57, sau khi đo, nên git log không chứng minh thứ tự; bằng chứng thứ tự là mtime ghi trong matrix.json, và `predictions_sha` `33be19be329c537e` khớp với nội dung file hiện tại (file không bị sửa sau khi đo).

## 1. Dự đoán so với số đo (9 ô)

Speed-up = thời gian sequential / thời gian của mode (sequential: w1 2.576 s, w2 1.924 s, w3 6.573 s).

| Workload | Mode | Dự đoán | Đo được | Nhận xét |
|---|---|---|---|---|
| w1 (CPU, giữ GIL) | threads | 0.95 | 1.19 | Đúng hướng: GIL chặn song song, chỉ nhỉnh hơn 1 chút. |
| w1 | processes | 5.5 | 2.02 | Sai nhiều: xem mục 2, chi phí spawn trên Windows và chỉ 16 task. |
| w1 | async | 1.0 | 1.07 | Đúng: CPU trong coroutine không nhường cho ai. |
| w2 (sha256, nhả GIL) | threads | 5.5 | 5.51 | Đúng: hashlib nhả GIL trong C. |
| w2 | processes | 5.0 | 2.11 | Sai: spawn + gửi dữ liệu giữa process ăn mất phần lớn lợi ích vì mỗi task chỉ ~0.12 s. |
| w2 | async | 1.0 | 1.13 | Đúng: hàm blocking chạy trong event loop. |
| w3 (IO 60 ms) | threads | 7.5 | 7.41 | Đúng: chờ socket nhả GIL. |
| w3 | processes | 5.5 | 3.96 | Thấp hơn dự đoán: tốn spawn, nhưng vẫn tận dụng được chờ IO song song. |
| w3 | async | 7.8 | 7.26 | Gần đúng: song song nhờ Semaphore(8), hơi tốn overhead event loop. |

Rút ra: 6/9 ô đúng trong khoảng ±10–15%. Cả 3 ô sai đều là `processes`; mình đã đánh giá thấp chi phí khởi động process `spawn` trên Windows so với khối lượng việc (16 task cho w1/w2).

## 2. Hệ số Amdahl s (W1, processes)

Thời gian đo (w1, processes): n=1 2.657 s, n=2 1.683 s, n=4 1.249 s, n=8 1.218 s.
Speed-up S(n) = T(1)/T(n): 1.58, 2.13, 2.18 cho n = 2, 4, 8.
Từ S(n) = 1/(s + (1−s)/n): s ≈ 0.27 (n=2), 0.29 (n=4), 0.38 (n=8). Mình lấy s ≈ 0.3, nghĩa là trần lý thuyết 1/s ≈ 3.3×; số đo đã bão hòa ở ~2.2× từ n=4.

Phần "tuần tự" ở đây chủ yếu là khởi động process spawn và import lại module, cộng với chỉ có 16 task nên n=8 chỉ còn 2 task mỗi worker (hết việc để chia). Hệ quả cho S3: không tăng số process trong một pod, mà tăng số pod và để scale theo hàng đợi.

Shard: 6000 key, 4 worker, mỗi key xử lý đúng một lần (0 trùng, 0 thiếu), lệch tải max/mean = 1.017, dùng blake2b trên toàn bộ parcel_id.

## 3. So sánh policy cpu và queue bằng số của mình

Seed 1420, T_cold = 0.193 s (từ `results/s1.json`), 2375 task.

| Chỉ số | cpu | queue |
|---|---|---|
| p95 thời gian chờ | 215 s | 1 s |
| Tỉ lệ vi phạm SLO (2 s) | 95.5% | 0% |
| Worker-giây | 299 | 460 |
| Chi phí (có phạt trễ) | 50178.4 | 460.0 |
| Số lần đổi quy mô | 0 | 8 |

Policy cpu không scale lần nào: CPU chỉ ~15% (worker chủ yếu chờ IO), trong khi hàng đợi dài tới 1773 task. CPU đo mức bận của máy, không đo việc đang chờ; với tải IO thì tín hiệu đúng là độ dài hàng đợi. Policy queue tốn thêm 54% worker-giây (460 so với 299) nhưng loại bỏ hoàn toàn vi phạm SLO, nên rẻ hơn rất nhiều khi tính phạt trễ.
