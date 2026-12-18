#!/usr/bin/env python3
"""Where does one plate-encoder call spend its time? Run in the container on one card.
Stages per call: (1) comp(x) returns, (2) .cpu() of both outputs, (3) .float(). Also a torch.profiler CPU table.
Repeat for several torch thread counts: if (1)+(2) shrink with threads, the time is host-side CPU work."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spyre_run_plate import load_kit_model, preprocess  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--backend", default="sendnn")
    ap.add_argument("--profile", action="store_true", help="also print torch.profiler top CPU ops (at the last thread count)")
    ap.add_argument("--out", default="results_run/plate_enc_profile.json")
    a = ap.parse_args()
    import torch
    if a.backend == "sendnn":
        import torch_sendnn  # noqa: F401
    kit = Path(__file__).resolve().parent
    x16 = preprocess(torch, np.random.default_rng(0).integers(0, 255, (1, 64, 80, 3), dtype=np.uint8)).half()
    comp = torch.compile(load_kit_model(kit, "plate_ocr_v5_enc"), backend=a.backend, dynamic=False)
    with torch.no_grad():
        for _ in range(10):
            [t.cpu().float() for t in comp(x16)]
    rows = []
    for nt in a.threads:
        torch.set_num_threads(nt)
        t_call, t_cpu, t_f = [], [], []
        with torch.no_grad():
            for _ in range(a.iters):
                t0 = time.perf_counter()
                o = comp(x16)
                t1 = time.perf_counter()
                c = [t.cpu() for t in o]
                t2 = time.perf_counter()
                [t.float() for t in c]
                t3 = time.perf_counter()
                t_call.append((t1 - t0) * 1000); t_cpu.append((t2 - t1) * 1000); t_f.append((t3 - t2) * 1000)
        row = {"threads": nt, "call_ms": round(statistics.median(t_call), 2), "cpu_copy_ms": round(statistics.median(t_cpu), 2),
               "float_ms": round(statistics.median(t_f), 2),
               "total_ms": round(statistics.median(t_call) + statistics.median(t_cpu) + statistics.median(t_f), 2)}
        print(json.dumps(row), flush=True)
        rows.append(row)
    if a.profile:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof, torch.no_grad():
            for _ in range(20):
                [t.cpu().float() for t in comp(x16)]
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=8, max_name_column_width=40))
        print("--- CPU conv ops by input shape ---")
        print(prof.key_averages(group_by_input_shape=True).table(
            sort_by="self_cpu_time_total", row_limit=6, max_name_column_width=30, max_shapes_column_width=110))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
