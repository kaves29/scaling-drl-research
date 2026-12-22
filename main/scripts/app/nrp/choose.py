"""Turns benchmark lines into the two packing numbers: seeds per process and processes per GPU.

    python choose.py best-k   bench.jsonl           # prints "D2W512=K D4W1024=K D4W1536=K"
    python choose.py workers  bench.jsonl GPU_GB    # prints the processes that fit and help on a GPU of this size
"""

import json
import sys


def rows(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.startswith("{")]


def best_k(table):
    """Per critic: the fewest GPU hours per run while at most 80% of the memory is used."""
    best = {}
    for r in table:
        if r.get("workers", 1) != 1 or r["gpu_memory_used_gb"] > 0.8 * r["gpu_memory_total_gb"]:
            continue
        if r["critic"] not in best or r["gpu_hours_per_run"] < best[r["critic"]]["gpu_hours_per_run"]:
            best[r["critic"]] = r
    return best


def workers(table, gpu_gb, cap=8):
    """Smallest over the tested critics of the W with the fewest GPU hours per run, then cut to what fits."""
    chosen = best_k(table)
    wanted = cap
    for critic in {r["critic"] for r in table if r.get("workers", 1) > 1}:
        cost = {1: chosen[critic]["gpu_hours_per_run"]}
        for r in table:
            w = r.get("workers", 1)
            if r["critic"] == critic and w > 1:
                cost[w] = max(cost.get(w, 0), r["gpu_hours_per_run"] / w)
        wanted = min(wanted, min(cost, key=cost.get))
    largest = max(r["gpu_memory_used_gb"] for r in chosen.values())
    return max(1, min(wanted, int(0.85 * gpu_gb / largest)))


if __name__ == "__main__":
    table = rows(sys.argv[2])
    if sys.argv[1] == "best-k":
        chosen = best_k(table)
        missing = {"D2W512", "D4W1024", "D4W1536"} - set(chosen)
        if missing:
            raise SystemExit(f"[choose] no usable benchmark for {sorted(missing)}")
        print(" ".join(f"{c}={r['seeds']}" for c, r in sorted(chosen.items())))
    else:
        print(workers(table, float(sys.argv[3])))
