#!/usr/bin/env python3
"""Per-op CPU cost of the plate decoder's attention step on this machine (1 thread by default).
Shapes of one step for a batch: P+q [B,484,288]. Prints ms per call and ns per element, for the real ops and for tanh
alternatives; plus the exp-form of tanh (and its max error) and the whole decoder with native vs exp-form tanh.
No card needed."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def t_ms(fn, n=30):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    B = a.batch
    P = torch.randn(B, 484, 288); q = torch.randn(B, 288); v = torch.randn(288); E = torch.randn(B, 484, 288)
    w = torch.softmax(torch.randn(B, 484), -1); buf = torch.empty_like(P); n = P.numel()
    rows = []

    def add(name, fn):
        ms = t_ms(fn)
        rows.append({"op": name, "ms": round(ms, 3), "ns_per_elem": round(ms * 1e6 / n, 2)})
        print(json.dumps(rows[-1]), flush=True)

    add("add P+q (broadcast, out=)", lambda: torch.add(P, q.unsqueeze(1), out=buf))
    add("tanh (inplace)", lambda: torch.tanh(buf, out=buf))
    add("exp (inplace)", lambda: torch.exp(buf, out=buf))
    add("sigmoid (inplace)", lambda: torch.sigmoid(buf, out=buf))
    add("mul_ scalar", lambda: buf.mul_(1.0))
    add("reciprocal_", lambda: buf.reciprocal_())
    add("tanh via exp (6 passes)", lambda: buf.mul_(2.0).exp_().add_(1.0).reciprocal_().mul_(-2.0).add_(1.0))
    add("matvec buf@v", lambda: buf @ v)
    add("bmm w@E", lambda: torch.bmm(w.unsqueeze(1), E))
    add("E@Wc.T (once/plate)", lambda: E @ torch.randn(288, 288))
    x = torch.randn(1000000) * 3
    err = (1 - 2 / (torch.exp(2 * x) + 1) - torch.tanh(x)).abs().max().item()
    print(json.dumps({"exp_form_tanh_max_abs_error": err}))
    from plate_decoder_fast import load_fast_decoder
    feat = torch.randn(B, 484, 1, 288) * 0.5
    for impl in ("native", "exp", "exp2"):
        dec = load_fast_decoder(Path(__file__).resolve().parent, impl)
        with torch.no_grad():
            ms = t_ms(lambda: dec(feat), 8)
            ref = load_fast_decoder(Path(__file__).resolve().parent, "native")(feat)
            same = bool((dec(feat)[0] == ref[0]).all())
        print(json.dumps({"decoder_tanh_impl": impl, "batch": B, "ms_per_plate": round(ms / B, 2), "classes_equal_native": same}), flush=True)


if __name__ == "__main__":
    main()
