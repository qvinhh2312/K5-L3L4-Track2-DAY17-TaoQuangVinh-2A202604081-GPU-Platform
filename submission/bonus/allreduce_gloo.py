"""Bonus · gloo all-reduce on CPU, compared with the ring formula.

Run from the repo root:
    python submission/bonus/allreduce_gloo.py
    python submission/bonus/allreduce_gloo.py --ns 2,3,4 --sizes-mb 1,4,16,64 --iters 20

Ring all-reduce moves 2(N-1)/N * S bytes through each link, so the model is
    t(N, S) = 2(N-1)/N * S / B
with S = bytes in the tensor and B = bandwidth of one link (bytes/s). B is not known in
advance: it is fitted from the measurements, then every measured point is compared with
the formula. Nothing here is hard-coded; the JSON is produced by this script.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import socket
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, n: int, port: int, sizes: list[int], iters: int, warmup: int, q) -> None:
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=n,
                            timeout=datetime.timedelta(seconds=120))
    for size in sizes:
        x = torch.ones(size // 4, dtype=torch.float32)
        for _ in range(warmup):
            dist.all_reduce(x)
        dist.barrier()
        times = []
        for _ in range(iters):
            x.fill_(1.0)
            dist.barrier()
            t0 = time.perf_counter()
            dist.all_reduce(x)
            times.append(time.perf_counter() - t0)
        # correctness: sum of n ones is n on every element
        ok = bool(torch.all(x == float(n)).item())
        q.put((rank, size, times, ok))
    dist.destroy_process_group()


def measure(n: int, sizes: list[int], iters: int, warmup: int) -> dict[int, dict]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_worker, args=(r, n, port, sizes, iters, warmup, q)) for r in range(n)]
    for p in procs:
        p.start()
    got: dict[int, dict[int, list]] = {s: {} for s in sizes}
    ok_all = {s: True for s in sizes}
    for _ in range(n * len(sizes)):
        rank, size, times, ok = q.get(timeout=600)
        got[size][rank] = times
        ok_all[size] &= ok
    for p in procs:
        p.join()
    out = {}
    for size in sizes:
        # a collective ends when the slowest rank ends: take the max over ranks per iteration
        per_iter = [max(got[size][r][i] for r in range(n)) for i in range(iters)]
        out[size] = {"median_s": statistics.median(per_iter), "min_s": min(per_iter), "max_s": max(per_iter),
                     "correct": ok_all[size]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="2,3,4", help="process counts")
    ap.add_argument("--sizes-mb", default="1,4,16,64", help="tensor sizes in MiB (float32)")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "results" / "bonus" / "allreduce_gloo.json"))
    a = ap.parse_args()
    ns = [int(x) for x in a.ns.split(",")]
    sizes = [int(float(x) * 1024 * 1024) for x in a.sizes_mb.split(",")]

    rows = []
    for n in ns:
        print(f"[gloo] N={n} ...", flush=True)
        res = measure(n, sizes, a.iters, a.warmup)
        for size, r in res.items():
            x = 2 * (n - 1) / n * size            # bytes through each link, per the ring formula
            rows.append({"n": n, "size_bytes": size, "ring_bytes": x, **r})

    # fit 1/B by least squares through the origin: t = ring_bytes / B
    xs = np.array([r["ring_bytes"] for r in rows])
    ts = np.array([r["median_s"] for r in rows])
    inv_b = float((xs * ts).sum() / (xs * xs).sum())
    b = 1.0 / inv_b
    for r in rows:
        r["predicted_s"] = r["ring_bytes"] / b
        r["measured_over_predicted"] = r["median_s"] / r["predicted_s"]
        r["effective_B_GBps"] = r["ring_bytes"] / r["median_s"] / 1e9
    ss_res = float(((ts - xs / b) ** 2).sum())
    ss_tot = float(((ts - ts.mean()) ** 2).sum())

    print("\n  N   size MiB   measured ms   predicted ms   meas/pred   effective B (GB/s)")
    for r in rows:
        print(f"  {r['n']}   {r['size_bytes'] / 2**20:8.1f}   {r['median_s'] * 1e3:11.2f}   "
              f"{r['predicted_s'] * 1e3:12.2f}   {r['measured_over_predicted']:9.2f}   {r['effective_B_GBps']:10.2f}")
    print(f"\n  fitted B = {b / 1e9:.2f} GB/s   (R^2 of t = 2(N-1)/N * S / B: {1 - ss_res / ss_tot:.3f})")
    if not all(r["correct"] for r in rows):
        print("  WARNING: at least one all-reduce returned a wrong sum")

    out = {
        "what": "gloo all-reduce (CPU, loopback) vs ring formula t = 2(N-1)/N * S / B",
        "time": time.time(),
        "env": {"python": platform.python_version(), "torch": torch.__version__, "os": platform.platform(),
                "cpu_count": os.cpu_count(), "backend": "gloo"},
        "params": {"ns": ns, "sizes_bytes": sizes, "iters": a.iters, "warmup": a.warmup},
        "fit": {"B_bytes_per_s": b, "r2": 1 - ss_res / ss_tot},
        "rows": rows,
    }
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  wrote {path}")


if __name__ == "__main__":
    main()
