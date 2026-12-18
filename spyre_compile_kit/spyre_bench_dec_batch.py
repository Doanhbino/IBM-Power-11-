#!/usr/bin/env python3
"""Plate OCR decoder (13-step LSTM attention) on CPU at several batch sizes and thread counts.
Checks that a batch gives the same classes as running its plates one by one, then times it.
Encoder output is computed on CPU FP32 (random plates, seeded); no card needed. Run in the container or the venv."""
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
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--impl", choices=["fast", "graph"], default="fast")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--out", default="results_run/plate_dec_batch.json")
    a = ap.parse_args()
    import torch
    kit = Path(__file__).resolve().parent
    enc = load_kit_model(kit, "plate_ocr_v5_enc").float()
    from plate_decoder_fast import load_fast_decoder
    dec = load_fast_decoder(kit) if a.impl == "fast" else load_kit_model(kit, "plate_ocr_v5_dec").float()
    ref_dec = load_kit_model(kit, "plate_ocr_v5_dec").float()
    nmax = max(a.batches)
    imgs = np.random.default_rng(0).integers(0, 255, (nmax, 64, 80, 3), dtype=np.uint8)
    with torch.no_grad():
        feats = torch.cat([enc(preprocess(torch, imgs[i:i + 1]))[0] for i in range(nmax)], 0)  # [nmax,484,1,288]
        singles = [ref_dec(feats[i:i + 1])[0].reshape(-1).numpy() for i in range(nmax)]
    rows = []
    for b in a.batches:
        with torch.no_grad():
            got = dec(feats[:b])[0].numpy().reshape(b, -1)
        same = all((got[i] == singles[i]).all() for i in range(b))
        for nt in a.threads:
            torch.set_num_threads(nt)
            ts = []
            with torch.no_grad():
                for _ in range(2):
                    dec(feats[:b])
                for _ in range(a.iters):
                    t0 = time.perf_counter()
                    dec(feats[:b])
                    ts.append((time.perf_counter() - t0) * 1000)
            p50 = statistics.median(ts)
            row = {"impl": a.impl, "batch": b, "threads": nt, "classes_equal_to_graph": bool(same), "p50_ms": round(p50, 2),
                   "ms_per_plate": round(p50 / b, 2), "plates_per_s": round(b / p50 * 1000, 1),
                   "core_ms_per_plate": round(p50 * nt / b, 2)}
            print(json.dumps(row), flush=True)
            rows.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
