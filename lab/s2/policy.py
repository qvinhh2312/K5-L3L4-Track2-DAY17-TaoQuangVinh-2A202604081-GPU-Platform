"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on queue backlog, arrival-rate trend, and cold-start awareness."""
    cur = obs.ready + obs.starting
    cap = max(1e-6, obs.capacity)
    prev_w = mem.get("prev_w", 0)
    prev_t = mem.get("prev_t", obs.t)
    dt = max(1.0, obs.t - prev_t) if obs.t > prev_t else float(DECIDE_EVERY)

    if obs.waiting > 0 or prev_w > 0:
        dw = (obs.waiting - prev_w) / dt
        arr_est = max(0.0, obs.ready * cap + dw)
        prev_arr = mem.get("arr_ema", arr_est)
        arr_ema = 0.65 * arr_est + 0.35 * prev_arr
    else:
        arr_ema = mem.get("arr_ema", 0.0) * 0.5

    mem["prev_w"] = obs.waiting
    mem["prev_t"] = obs.t
    mem["arr_ema"] = arr_ema

    if obs.waiting > 0:
        # Target enough workers to sustain estimated arrival rate and clear backlog in one interval.
        desired_up = math.ceil((max(arr_ema, obs.ready * cap) + obs.waiting / DECIDE_EVERY) / cap)
        # If cold start is long and existing (ready + starting) workers will already drain the queue
        # well before a newly spawned worker would become ready, avoid paying wasted cold-start cost.
        if obs.cold_s >= 15 and cur > 0 and cur * cap > arr_ema:
            est_clear_s = obs.waiting / max(1e-6, cur * cap - arr_ema)
            if est_clear_s <= obs.cold_s * 0.5:
                desired_up = cur
        desired = max(cur, desired_up)
    else:
        desired = cur

    hist = mem.setdefault("hist", [])
    idle_need = (MIN_WORKERS if prev_w == 0 else max(MIN_WORKERS, cur - 1)) if obs.waiting == 0 else desired
    hist.append((obs.t, desired if obs.waiting > 0 else idle_need))
    cooldown = max(15.0, min(35.0, obs.cold_s * 0.75))
    hist = [(t, d) for t, d in hist if obs.t - t <= cooldown]
    mem["hist"] = hist

    if obs.waiting == 0:
        desired = min(cur, max(d for _, d in hist))

    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
