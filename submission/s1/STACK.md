# Stack GPU · S1 (`results/env.json`)

## 1. Chuỗi từ phần cứng đến framework (máy đo S1: Colab Tesla T4)

Dữ liệu từ [`results/env.json`](../../results/env.json):

```text
[Framework / Python]   Python 3.13.16 · PyTorch 2.14.1+cu130
         │
         ▼
[DL Libraries]         cuDNN 92800 (v9.2.8) · cuBLAS / NCCL
         │
         ▼
[CUDA Runtime]         CUDA Runtime 13.0 (libcudart đóng gói trong wheel +cu130)
         │
         ▼
[NVIDIA Driver]        Driver 580.82.07 (libcuda.so User-mode Driver + nvidia.ko Kernel Driver, Linux 6.6.159+)
         │
         ▼
[Hardware / GPU]       NVIDIA Tesla T4 · 15,360 MiB VRAM · Compute Capability 7.5 (sm_75, Turing)
                       Host: x86_64, 2 vCPU
```

> Ghi chú đối chiếu laptop cá nhân ([`results/local.json`](../../results/local.json)): Windows 11, 12 logical CPUs, NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB, Driver 566.07, `sm_86` Ampere). Vì S1 cần đo trên cùng một GPU để so sánh công bằng với `bench_baseline.json`, toàn bộ phép đo S1 thuộc về môi trường **Colab Tesla T4 (`sm_75`)**.

---

## 2. Trả lời hai câu hỏi kiến trúc

### Câu 1: Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và ở tầng nào?

- **Thông báo lỗi điển hình:** `CUDA driver version is insufficient for CUDA runtime version` (mã lỗi CUDA `cudaErrorInsufficientDriver`, thường xuất hiện dưới dạng `RuntimeError` hoặc `torch.cuda.is_available() == False` kèm cảnh báo driver quá cũ khi khởi tạo context CUDA).
- **Tầng xảy ra lỗi:** Giao tiếp giữa **CUDA Runtime (`libcudart`, đi kèm wheel PyTorch)** và **CUDA Driver API / Kernel Driver (`libcuda.so` + `nvidia.ko`)**.
- **Vì sao:** NVIDIA Driver hỗ trợ tương thích ngược (*backward compatible*: driver mới chạy được CUDA runtime cũ), nhưng không hỗ trợ runtime có ABI/tính năng mới hơn mức driver hiện tại cung cấp (trừ trường hợp minor-version compatibility cùng major CUDA version).

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?

- **Kết quả khi chạy:** Chương trình sẽ thất bại ngay khi launch CUDA kernel đầu tiên với lỗi **`CUDA error: no kernel image is available for execution on the device`** (`cudaErrorNoKernelImageForDevice`).
- **Giải thích theo kiến trúc:**
  - GPU đo S1 là **Tesla T4 (`sm_75`, Turing)** (và GPU laptop là **RTX 3050 `sm_86`, Ampere**), đều có kiến trúc cũ hơn `sm_90` (Hopper / H100).
  - Mã máy SASS biên dịch riêng cho `sm_90` không tương thích tập lệnh với `sm_75`. Kể cả khi image có kèm PTX của `compute_90`, driver cũng **không thể JIT-compile ngược** từ PTX đời mới xuống kiến trúc `sm_75` cũ hơn (PTX chỉ forward-compatible lên GPU cùng hoặc mới hơn).
