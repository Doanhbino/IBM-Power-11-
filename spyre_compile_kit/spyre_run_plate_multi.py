#!/usr/bin/env python3
"""Plate OCR on N Spyre cards in parallel (one process per card). Run inside the vllm-spyre container.

Orchestrator: for each card count in --counts it spawns one worker per card
(`source spyre_env.sh <BDF>` then this script with --worker), waits until every worker has compiled and warmed up,
then releases them at the same instant; each worker loops for --seconds and counts completed iterations.
Worker loop (batch 1, random plate, preprocess excluded):  encoder on its card  [+ CPU decoder if --decoder].
Reports per-worker and total plates/s plus latency p50/p95. One run per config, random input only.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CARDS = ["0484:80:00.0", "0483:70:00.0", "0482:60:00.0", "0481:50:00.0",
         "0485:90:00.0", "0486:a0:00.0", "0182:60:00.0", "0181:50:00.0"]
HERE = Path(__file__).resolve().parent


def worker(a) -> None:
    import os
    wd = Path(f"/tmp/plate_multi_cwd_{os.getpid()}_{a.tag}")   # private cwd: the compiler writes export_dtcompiler/r0_1 there
    wd.mkdir(parents=True, exist_ok=True)
    os.chdir(wd)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(a.dec_threads if a.decoder else a.enc_threads)
    sys.path.insert(0, str(HERE))
    import numpy as np
    import torch
    from spyre_run_plate import load_kit_model, preprocess
    torch.set_num_threads(a.dec_threads if a.decoder else a.enc_threads)
    if a.backend == "sendnn":
        import torch_sendnn  # noqa: F401
    x16 = preprocess(torch, np.random.default_rng(0).integers(0, 255, (a.batch, 64, 80, 3), dtype=np.uint8)).half()
    enc = load_kit_model(HERE, "plate_ocr_v5_enc")
    if a.decoder and a.dec_impl == "fast":
        from plate_decoder_fast import load_fast_decoder
        dec = load_fast_decoder(HERE)
    else:
        dec = load_kit_model(HERE, "plate_ocr_v5_dec").float() if a.decoder else None
    box = {}

    def once():
        with torch.no_grad():
            o = [t.detach().cpu().float() for t in box["comp"](x16)]
            if dec is not None:
                dec(*o)

    attempts = 0
    while True:  # compile can fail intermittently when many cards compile at once: retry, and report it
        attempts += 1
        try:
            torch._dynamo.reset()
            box["comp"] = torch.compile(enc, backend=a.backend, dynamic=False)
            for _ in range(a.warmup):
                once()
            break
        except Exception as e:  # noqa: BLE001
            print(f"compile/warmup attempt {attempts} failed: {str(e).splitlines()[-1][:200]}", file=sys.stderr, flush=True)
            if attempts >= a.compile_retries:
                raise
            time.sleep(3)
    d = Path(a.sync)
    (d / f"ready_{a.tag}").write_text(str(attempts))
    while not (d / "go").exists():
        time.sleep(0.01)
    t_go = float((d / "go").read_text())
    while time.time() < t_go:
        time.sleep(0.001)
    t_end = t_go + a.seconds
    lat = []
    while True:
        t0 = time.perf_counter()
        once()
        t1 = time.perf_counter()
        if time.time() > t_end:
            break
        lat.append((t1 - t0) * 1000)
    (d / f"res_{a.tag}.json").write_text(json.dumps({"card": a.card, "n": len(lat) * a.batch, "lat_ms": lat}))


def run_config(a, cards: list[str]) -> dict:
    sync = Path(tempfile.mkdtemp(prefix="plate_multi_"))
    procs = []
    for i, bdf in enumerate(cards):
        cmd = (f"cd {HERE} && " + ("" if a.no_env else f"source spyre_env.sh {bdf} >/dev/null && ") +
               f"exec python3 spyre_run_plate_multi.py --worker --card {bdf} --tag {i} --sync {sync} "
               f"--seconds {a.seconds} --warmup {a.warmup} --backend {a.backend} --dec-threads {a.dec_threads} --enc-threads {a.enc_threads} --compile-retries {a.compile_retries} --batch {a.batch} --dec-impl {a.dec_impl}"
               + (" --decoder" if a.decoder else ""))
        procs.append(subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.DEVNULL, stderr=open(sync / f"err_{i}.txt", "w")))
        time.sleep(a.stagger)
    t0 = time.time()
    while len(list(sync.glob("ready_*"))) < len(cards):
        if any(p.poll() is not None for p in procs):
            errs = {cards[i]: [ln for ln in (sync / f"err_{i}.txt").read_text().splitlines() if ln.strip()][-3:]
                    for i in range(len(cards)) if procs[i].poll() is not None}
            for p in procs:
                p.kill()
            return {"cards": len(cards), "error": "worker exited before ready", "stderr_tail": errs}
        if time.time() - t0 > a.ready_timeout:
            for p in procs:
                p.kill()
            return {"cards": len(cards), "error": "timeout waiting for workers"}
        time.sleep(0.2)
    (sync / "go").write_text(str(time.time() + 1.0))
    for p in procs:
        p.wait(timeout=a.seconds + 120)
    per, total = [], 0.0
    for i in range(len(cards)):
        f = sync / f"res_{i}.json"
        if not f.exists():
            per.append({"card": cards[i], "error": "no result"})
            continue
        r = json.loads(f.read_text())
        lat = sorted(r["lat_ms"])
        pps = r["n"] / a.seconds
        total += pps
        per.append({"card": r["card"], "n": r["n"], "plates_per_s": round(pps, 1),
                    "call_p50_ms": round(statistics.median(lat), 2) if lat else None,
                    "call_p95_ms": round(lat[int(0.95 * (len(lat) - 1))], 2) if lat else None})
    retries = {cards[i]: int((sync / f"ready_{i}").read_text()) - 1 for i in range(len(cards))
               if (sync / f"ready_{i}").exists() and int((sync / f"ready_{i}").read_text()) > 1}
    return {"cards": len(cards), "batch": a.batch, "decoder_on_cpu": a.decoder, "total_plates_per_s": round(total, 1),
            "compile_retries": retries, "per_card": per}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--card"); ap.add_argument("--tag"); ap.add_argument("--sync")
    ap.add_argument("--counts", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--cards", nargs="+", default=CARDS)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--decoder", action="store_true", help="also run the CPU decoder after each encoder call")
    ap.add_argument("--dec-threads", type=int, default=4, help="torch threads per worker when --decoder")
    ap.add_argument("--enc-threads", type=int, default=2, help="torch threads per worker without --decoder")
    ap.add_argument("--backend", default="sendnn")
    ap.add_argument("--no-env", action="store_true", help="do not source spyre_env.sh (local eager test)")
    ap.add_argument("--dec-impl", choices=["fast", "graph"], default="fast")
    ap.add_argument("--batch", type=int, default=1, help="plates per call: encoder on card and CPU decoder both batched")
    ap.add_argument("--compile-retries", type=int, default=3)
    ap.add_argument("--stagger", type=float, default=2.0, help="seconds between worker launches (compile storms)")
    ap.add_argument("--ready-timeout", type=float, default=900)
    ap.add_argument("--out", default="results_run/plate_multi.json")
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    res = []
    for n in a.counts:
        r = run_config(a, a.cards[:n])
        print(json.dumps(r), flush=True)
        res.append(r)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
