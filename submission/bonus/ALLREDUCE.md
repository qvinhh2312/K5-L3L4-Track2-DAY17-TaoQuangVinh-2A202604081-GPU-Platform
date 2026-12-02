# Bonus · gloo all-reduce so với công thức ring

## 1. Cách đo

- Script: `submission/bonus/allreduce_gloo.py`, tôi tự chạy lệnh và phân tích . Kết quả thô ở `results/bonus/`.
- Môi trường: một máy, Windows 11, 12 logical CPU, Python 3.12.5, torch 2.15.0+cpu, backend `gloo`, các process nói chuyện qua loopback `127.0.0.1`, start method `spawn`. Đây không phải mạng thật.
- Lệnh:
  - `python submission/bonus/allreduce_gloo.py` -> `allreduce_gloo.json` (run1; N = 2, 3, 4; 1, 4, 16, 64 MiB)
  - `python submission/bonus/allreduce_gloo.py --out results/bonus/allreduce_gloo_run2.json` (run2, cùng tham số)
  - `python submission/bonus/allreduce_gloo.py --out results/bonus/allreduce_gloo_run3.json` (run3, cùng tham số)
  - `python submission/bonus/allreduce_gloo.py --ns 2,3,4,6,8 --sizes-mb 8,32,128 --out results/bonus/allreduce_gloo_wide.json` (wide)
- Mỗi ô: tensor float32 toàn số 1, 5 vòng khởi động, 20 vòng đo, `barrier()` trước mỗi vòng. "Thời gian của một all-reduce" là thời gian rank chậm nhất trong vòng đó (một collective chỉ xong khi rank chậm nhất xong); mỗi ô lấy **trung vị** của 20 vòng. Mỗi ô còn lưu min và max.
- Kiểm tra đúng sai: sau all-reduce (tổng) mọi phần tử phải bằng N; `correct = true` ở tất cả các ô.
- Công thức: all-reduce vòng gồm reduce-scatter rồi all-gather, mỗi giai đoạn N−1 bước gửi S/N byte. Mỗi liên kết truyền 2(N−1)/N · S byte nên t = 2(N−1)/N · S / B. Hệ số 2(N−1)/N là 1.0 (N=2), 1.33 (N=3), 1.5 (N=4), 1.67 (N=6), 1.75 (N=8) và tiến về 2: thời gian gần như không phụ thuộc N, chỉ phụ thuộc S và B.
- B không được giả định mà được khớp bằng bình phương tối thiểu qua gốc tọa độ từ mọi ô của một lượt; sau đó mọi ô được so với giá trị dự đoán. "B hiệu dụng" của một ô là 2(N−1)/N · S / thời gian đo.

## 2. Kết quả

Trung vị thời gian (ms), ba lượt run1 / run2 / run3 (N = 2, 3, 4):

| N | 1 MiB | 4 MiB | 16 MiB | 64 MiB |
|---|---|---|---|---|
| 2 | 1.00 / 1.32 / 1.54 | 7.84 / 11.13 / 7.18 | 70.43 / 89.40 / 81.90 | 334.17 / 309.03 / 359.67 |
| 3 | 1.32 / 1.13 / 1.05 | 7.45 / 7.29 / 7.62 | 32.97 / 41.11 / 34.43 | 152.47 / 151.95 / 148.22 |
| 4 | 1.69 / 1.74 / 2.89 | 11.80 / 9.30 / 19.35 | 58.57 / 54.26 / 67.82 | 242.52 / 258.29 / 220.52 |

Lượt mở rộng wide (ms, một lượt):

| N | 8 MiB | 32 MiB | 128 MiB |
|---|---|---|---|
| 2 | 31.3 | 171.5 | 731.5 |
| 3 | 17.2 | 75.4 | 294.3 |
| 4 | 30.9 | 100.7 | 442.3 |
| 6 | 45.1 | 160.6 | 571.1 |
| 8 | 52.3 | 219.3 | 885.6 |

B khớp từ chính lượt đo và độ phù hợp của công thức:

| Lượt | B khớp (GB/s) | R² |
|---|---|---|
| run1 | 0.377 | 0.75 |
| run2 | 0.376 | 0.78 |
| run3 | 0.379 | 0.67 |
| wide | 0.340 | 0.77 |

Tỉ lệ đo / dự đoán trên 51 ô của cả bốn lượt nằm trong khoảng 0.28 đến 2.03; chỉ 13/51 ô nằm trong 0.8–1.25. Công thức giải thích khoảng 67–78% phương sai thời gian (R²), không phải gần như tất cả.

## 3. So với công thức ring

Tỉ lệ thời gian so với N=2, công thức dự đoán 1.33 (N=3) và 1.50 (N=4):

| Kích thước | N=3 / N=2 (run1, run2, run3) | N=4 / N=2 (run1, run2, run3) |
|---|---|---|
| 1 MiB | 1.32, 0.86, 0.68 | 1.70, 1.32, 1.87 |
| 4 MiB | 0.95, 0.65, 1.06 | 1.50, 0.84, 2.69 |
| 16 MiB | 0.47, 0.46, 0.42 | 0.83, 0.61, 0.83 |
| 64 MiB | 0.46, 0.49, 0.41 | 0.73, 0.84, 0.61 |

- Khớp ở tensor nhỏ: ở 1 MiB và 4 MiB, tỉ lệ N=4 / N=2 nằm trong 0.84–2.69 (công thức 1.5; run1 cho 1.70 và 1.50) và N=3 / N=2 trong 0.65–1.32 (công thức 1.33). Thời gian chỉ vài ms nên dao động giữa các lượt lớn; chỉ run1 khớp sát công thức.
- Không khớp ở tensor lớn: từ 16 MiB trở lên, **N=2 chậm hơn N=3 và N=4**, trái với dự đoán rằng thời gian tăng theo N.

## 4. Trả lời ba câu hỏi

**1. N=2 chậm hơn N=3 có lặp lại ở cả ba lượt không?** Có, ở tensor từ 16 MiB trở lên: ở 16 MiB và 64 MiB, N=2 chậm hơn N=3 trong cả ba lượt (6/6 ô), và lượt wide cũng cho N=2 chậm hơn N=3 ở 8, 32 và 128 MiB. Ở tensor nhỏ thì không ổn định: ở 4 MiB N=2 chậm hơn N=3 ở 2/3 lượt, ở 1 MiB chiều ngược lại ở run1. Hiện tượng cũng không hoàn toàn do nhiễu: ở 64 MiB thời gian min của N=2 (207, 146, 204 ms) vẫn lớn hơn của N=3 (104, 102, 118 ms). Tuy vậy ở 16 MiB min của N=2 và N=3 gần bằng nhau ở run1 và run2 (27.7 và 27.7; 25.9 và 27.2), nên một phần chênh lệch trung vị ở kích thước đó đến từ đuôi chậm của N=2 (median/min của N=2 ở 64 MiB là 1.61, 2.12, 1.76; của N=3 là 1.47, 1.49, 1.26).

**2. N=6 và N=8 có tiến về hằng như công thức không?** Không. Tỉ lệ so với N=2 (công thức 1.67 và 1.75):

| N | 8 MiB | 32 MiB | 128 MiB |
|---|---|---|---|
| 2 (công thức 1.00) | 1.00 | 1.00 | 1.00 |
| 3 (công thức 1.33) | 0.55 | 0.44 | 0.40 |
| 4 (công thức 1.50) | 0.99 | 0.59 | 0.60 |
| 6 (công thức 1.67) | 1.44 | 0.94 | 0.78 |
| 8 (công thức 1.75) | 1.67 | 1.28 | 1.21 |

Chỉ ở 8 MiB mới gần công thức (N=8: 1.67). Ở 32 và 128 MiB N=6 và N=8 chỉ bằng 0.78–1.28 lần N=2, vì N=2 vốn bất thường (chậm hơn N=3). Dùng N=3 làm mốc thay cho N=2 thì xu hướng rõ hơn: thời gian đo / thời gian công thức dự đoán từ mốc N=3 là

| N (công thức so với N=3) | 8 MiB | 32 MiB | 128 MiB |
|---|---|---|---|
| 4 (dự đoán gấp 1.12×) | 1.60 | 1.19 | 1.34 |
| 6 (dự đoán gấp 1.25×) | 2.10 | 1.70 | 1.55 |
| 8 (dự đoán gấp 1.31×) | 2.32 | 2.22 | 2.29 |

Nghĩa là từ N=3 lên N=8 thời gian tăng khoảng 3 lần (ví dụ 128 MiB: 294 -> 886 ms), trong khi công thức chỉ dự đoán tăng 1.31 lần. Thời gian **không** tiến về hằng trong dải N đã đo. Đây là số đo; nguyên nhân chưa kiểm chứng (xem mục 5).

**3. Vì sao B hiệu dụng giảm khi tensor lớn?** B hiệu dụng (GB/s) theo kích thước, run1:

| N | 1 MiB | 4 MiB | 16 MiB | 64 MiB |
|---|---|---|---|---|
| 2 | 1.05 | 0.53 | 0.24 | 0.20 |
| 3 | 1.06 | 0.75 | 0.68 | 0.59 |
| 4 | 0.93 | 0.53 | 0.43 | 0.42 |

và lượt wide:

| N | 8 MiB | 32 MiB | 128 MiB |
|---|---|---|---|
| 2 | 0.27 | 0.20 | 0.18 |
| 3 | 0.65 | 0.59 | 0.61 |
| 4 | 0.41 | 0.50 | 0.46 |
| 6 | 0.31 | 0.35 | 0.39 |
| 8 | 0.28 | 0.27 | 0.27 |

- **Số đo:** B hiệu dụng giảm khi S tăng ở mọi N, mạnh nhất ở N=2 (1.05 -> 0.20 GB/s từ 1 đến 64 MiB; wide: 0.27 -> 0.18 từ 8 đến 128 MiB). Bước giảm lớn nhất ở N=2 nằm giữa 4 và 16 MiB (0.53 -> 0.24). Với N=3 sụt ít hơn (1.06 -> 0.59). Mình chưa đo băng thông bộ nhớ của máy này nên không so B hiệu dụng (0.2–1.3 GB/s) với nó được.
- **Giả thuyết (chưa kiểm chứng, mình không có thí nghiệm riêng cho từng cái):**
  1. Bộ nhớ đệm CPU: tensor 1–4 MiB còn nằm trong cache, từ 16 MiB trở lên thì không, nên mỗi bước sao chép/cộng phải đi qua RAM. Phù hợp với bước giảm giữa 4 và 16 MiB, nhưng mình chưa biết kích thước cache của máy này.
  2. Một luồng TCP trên loopback: gloo gửi dữ liệu qua socket, tốc độ một kết nối bị giới hạn bởi copy trong kernel và cơ chế điều khiển luồng của TCP, nên không đạt băng thông bộ nhớ.
  3. Thuật toán và cách chia chunk của gloo khi chỉ có 2 process: nếu với N=2 mỗi bước gửi khối lớn hơn hẳn thì buffer vượt cache sớm hơn, giải thích N=2 chậm hơn N=3. Mình không đọc mã nguồn gloo nên không khẳng định.
  4. Tranh chấp CPU khi N lớn (12 logical CPU, N process mỗi process có thread riêng cho gloo) giải thích phần tăng theo N ở câu 2.

## 5. Phần không khớp và giới hạn

- Công thức ring chỉ mô hình hóa lượng byte trên mỗi liên kết với B hằng số; nó bỏ qua độ trễ mỗi bước (tăng theo 2(N−1) bước), chi phí cache, tranh chấp CPU và giao thức. Dữ liệu cho thấy ba điều đó đều đáng kể ở máy này.
- Một máy, loopback, 12 logical CPU dùng chung cho mọi process, không phải mạng thật; kết quả không suy ra được cho cụm nhiều máy.
- Mỗi ô chỉ 20 vòng; ở tensor nhỏ (1 ms) nhiễu chiếm phần lớn (max lớn hơn trung vị nhiều lần). Ba lượt cùng tham số lệch nhau đến 2× ở một số ô nhỏ.
- Lượt wide chỉ chạy một lần, nên kết luận về N=6 và N=8 chưa có lượt lặp.
- torch 2.15.0+cpu; không thử các tuỳ chọn khác của gloo hay NCCL (không có GPU nhiều card).
