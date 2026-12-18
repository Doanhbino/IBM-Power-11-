#!/usr/bin/env python3
"""Plate OCR encoder (plate_ocr_v5_enc) at batch 1/4/8 on Spyre vs CPU. Run inside the vllm-spyre container.
Random uint8 plates (seeded); parity per sample against CPU FP32 of the same graph. One card, sequential."""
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


def timed(fn, n):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--backend", default="sendnn")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default="results_run/plate_batch.json")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    if a.backend == "sendnn":
        import torch_sendnn  # noqa: F401
    kit = Path(__file__).resolve().parent
    rng = np.random.default_rng(0)
    rows = []
    for b in a.batches:
        imgs = rng.integers(0, 255, (b, 64, 80, 3), dtype=np.uint8)
        x32 = preprocess(torch, imgs)
        ref = load_kit_model(kit, "plate_ocr_v5_enc").float()
        with torch.no_grad():
            r = [t.float() for t in ref(x32)]
        cpu_ms = statistics.median(timed(lambda: ref(x32), max(5, a.iters // 5)))
        m = load_kit_model(kit, "plate_ocr_v5_enc")
        torch._dynamo.reset()
        comp = torch.compile(m, backend=a.backend, dynamic=False)
        x16 = x32.half()
        row = {"batch": b, "cpu_fp32_encoder_p50_ms": round(cpu_ms, 2)}
        try:
            def run():
                with torch.no_grad():
                    return [t.detach().cpu().float() for t in comp(x16)]
            t0 = time.perf_counter()
            o = run()
            row["compile_plus_first_run_s"] = round(time.perf_counter() - t0, 2)
            for _ in range(a.warmup):
                run()
            ts = timed(run, a.iters)
            p50 = statistics.median(ts)
            row.update(spyre_p50_ms=round(p50, 2), spyre_p95_ms=round(float(np.percentile(ts, 95)), 2),
                       plates_per_s=round(b / p50 * 1000, 1), ms_per_plate=round(p50 / b, 2))
            row["min_cosine_per_sample"] = round(min(
                float(torch.nn.functional.cosine_similarity(x[i].flatten(), y[i].flatten(), dim=0))
                for x, y in zip(o, r) for i in range(b)), 5)
        except Exception as e:  # noqa: BLE001
            row["error"] = str(e).splitlines()[-1][:100]
        print(json.dumps(row), flush=True)
        rows.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
