#!/usr/bin/env python3
"""Decoupled plate OCR pipeline benchmark: one encoder process per Spyre card (batch B) -> bounded queue ->
a pool of CPU decoder processes (1 torch thread each). Encoder and decoder run at the same time; the
number of decoder processes and the batch are tunable. Run inside the vllm-spyre container.

Encoder processes create random plates (seeded), run plate_ocr_v5_enc on their card, and push the fp16 features
[B,484,1,288] into the queue. Decoder processes run plate_ocr_v5_dec (FP32) on them. Reported: plates fully decoded per
second in the measurement window, and how often encoders had to wait for a free queue slot (CPU is the limit if high).
Per-card env comes from `source spyre_env.sh <BDF>` (captured once per card)."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue as pyqueue
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARDS = ["0484:80:00.0", "0483:70:00.0", "0482:60:00.0", "0481:50:00.0",
         "0485:90:00.0", "0486:a0:00.0", "0182:60:00.0", "0181:50:00.0"]


def card_env(bdf: str) -> dict:
    out = subprocess.run(["bash", "-c", f"cd {HERE} && source spyre_env.sh {bdf} >/dev/null && env -0"],
                         capture_output=True, check=True).stdout.decode()
    return dict(kv.split("=", 1) for kv in out.split("\0") if "=" in kv)


def encoder_proc(idx, env, a, q, ready, go, stop, res_q):
    os.environ.update(env)
    # the DeepRT compiler writes export_dtcompiler/r0_1/... relative to the cwd (every process is rank 0):
    # a private cwd per encoder keeps concurrent compiles from clobbering each other's files
    wd = Path(f"/tmp/plate_pipe_cwd_{os.getpid()}_{idx}")
    wd.mkdir(parents=True, exist_ok=True)
    os.chdir(wd)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(a.enc_threads)   # a BLAS pool sized to the logical CPUs (240) per process exhausts pids
    sys.path.insert(0, str(HERE))
    import numpy as np
    import torch
    from spyre_run_plate import load_kit_model, preprocess
    torch.set_num_threads(a.enc_threads)
    if a.backend == "sendnn":
        import torch_sendnn  # noqa: F401
    x16 = preprocess(torch, np.random.default_rng(idx).integers(0, 255, (a.batch, 64, 80, 3), dtype=np.uint8)).half()
    attempts = 0
    while True:   # compile can fail intermittently when many cards compile at once
        attempts += 1
        try:
            torch._dynamo.reset()
            comp = torch.compile(load_kit_model(HERE, "plate_ocr_v5_enc"), backend=a.backend, dynamic=False)
            with torch.no_grad():
                for _ in range(a.warmup):
                    comp(x16)[0].cpu()
            break
        except Exception as e:  # noqa: BLE001
            print(f"encoder {idx}: compile attempt {attempts} failed: {str(e).splitlines()[-1][:160]}", file=sys.stderr, flush=True)
            if attempts >= 3:
                raise
            time.sleep(3)
    ready.put(1)
    go.wait()
    produced = blocked = 0.0
    while not stop.is_set():
        with torch.no_grad():
            f = comp(x16)[0].detach().cpu().numpy()          # fp16 [B,484,1,288]
        t0 = time.perf_counter()
        while not stop.is_set():
            try:
                q.put(f, timeout=0.2)
                break
            except pyqueue.Full:
                continue
        blocked += time.perf_counter() - t0
        produced += a.batch
    res_q.put(("enc", idx, produced, blocked))


def decoder_proc(idx, a, q, ready, go, stop, res_q):
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(a.dec_threads)
    sys.path.insert(0, str(HERE))
    import numpy as np
    import torch
    from spyre_run_plate import load_kit_model
    torch.set_num_threads(a.dec_threads)
    if a.dec_impl == "fast":
        from plate_decoder_fast import load_fast_decoder
        dec = load_fast_decoder(HERE)
    else:
        dec = load_kit_model(HERE, "plate_ocr_v5_dec").float()
    with torch.no_grad():
        dec(torch.zeros(a.batch, 484, 1, 288))
    ready.put(1)
    go.wait()
    done = []   # (time, plates)
    while True:
        try:
            f = q.get(timeout=0.3)
        except pyqueue.Empty:
            if stop.is_set():
                break
            continue
        with torch.no_grad():
            dec(torch.from_numpy(f).float())
        done.append((time.time(), a.batch))
    res_q.put(("dec", idx, done))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cards", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--dec-procs", type=int, default=12)
    ap.add_argument("--dec-threads", type=int, default=1)
    ap.add_argument("--dec-impl", choices=["fast", "graph"], default="fast", help="fast = plate_decoder_fast.py, graph = ONNX interpreter")
    ap.add_argument("--enc-threads", type=int, default=1)
    ap.add_argument("--queue", type=int, default=0, help="queue slots (default 2 x decoder processes)")
    ap.add_argument("--ready-timeout", type=float, default=420.0)
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--backend", default="sendnn")
    ap.add_argument("--no-env", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ctx = mp.get_context("spawn")
    q = ctx.Queue(maxsize=a.queue or 2 * a.dec_procs)
    n_workers = a.cards + a.dec_procs
    ready, go, stop, res_q = ctx.Queue(), ctx.Event(), ctx.Event(), ctx.Queue()
    procs = []
    for i, bdf in enumerate(CARDS[:a.cards]):
        env = {} if a.no_env else card_env(bdf)
        p = ctx.Process(target=encoder_proc, args=(i, env, a, q, ready, go, stop, res_q))
        p.start(); procs.append(p); time.sleep(1.5)
    for i in range(a.dec_procs):
        p = ctx.Process(target=decoder_proc, args=(i, a, q, ready, go, stop, res_q))
        p.start(); procs.append(p)
    n_ready, t_wait = 0, time.time()
    while n_ready < n_workers:
        try:
            ready.get(timeout=1.0)
            n_ready += 1
            continue
        except pyqueue.Empty:
            pass
        dead = [(i, p.exitcode) for i, p in enumerate(procs) if not p.is_alive()]
        if dead or time.time() - t_wait > a.ready_timeout:
            stop.set(); go.set()
            for p in procs:
                p.kill()
            print(json.dumps({"error": "worker died before ready" if dead else "timeout waiting for workers",
                              "ready": n_ready, "of": n_workers,
                              "dead_idx_exitcode": dead, "note": "0..cards-1 are encoders (card order), then decoders"}), flush=True)
            return
    go.set()
    t0 = time.time()
    time.sleep(a.seconds)
    t1 = time.time()
    stop.set()
    enc, dec = [], []
    for _ in range(a.cards + a.dec_procs):
        r = res_q.get(timeout=120)
        (enc if r[0] == "enc" else dec).append(r)
    for p in procs:
        p.join(timeout=30)
    decoded = sum(n for r in dec for (t, n) in r[2] if t0 <= t <= t1)
    produced = sum(r[2] for r in enc)
    blocked = sum(r[3] for r in enc) / max(1e-9, a.cards * (t1 - t0))
    rep = {"cards": a.cards, "batch": a.batch, "dec_procs": a.dec_procs, "dec_threads": a.dec_threads, "dec_impl": a.dec_impl,
           "queue": a.queue or 2 * a.dec_procs, "decoded_plates_per_s": round(decoded / (t1 - t0), 1),
           "encoded_plates_per_s": round(produced / (t1 - t0), 1),
           "encoder_blocked_fraction": round(blocked, 2)}
    print(json.dumps(rep), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
