#!/usr/bin/env python3
"""Plate/helmet detector (plate_yolov5n_640, YOLOv5n, 3 classes) on Spyre. Run inside the vllm-spyre container.

  single card : compile, time (Spyre forward+copy, CPU decode+NMS), head parity vs CPU FP32, detections; optional CPU FP32 baseline.
  --cards N   : N card processes in parallel (one process per card, private cwd), each loops forward + copy + decode + NMS for
                --seconds; reports frames/s per card and total, latency p50/p95. Batch 1, preprocessing excluded.
Without --image the input is random noise (parity of the heads is meaningful, detection agreement is not)."""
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

import numpy as np

HERE = Path(__file__).resolve().parent
SLUG = "plate_yolov5n_640"
CARDS = ["0484:80:00.0", "0483:70:00.0", "0482:60:00.0", "0481:50:00.0",
         "0485:90:00.0", "0486:a0:00.0", "0182:60:00.0", "0181:50:00.0"]


def setup(a):
    sys.path.insert(0, str(HERE))
    import torch
    torch.set_num_threads(a.threads)
    if a.backend == "sendnn":
        import torch_sendnn  # noqa: F401
    from spyre_run_yolo11m_cut import letterbox, load_image, pct, postprocess
    from yolov5_decode import decode_heads, load_decode_cfg
    from yolov5_torch import load_graph
    mdir = HERE / "models" / SLUG
    if not (mdir / "weights_fp16.pt").is_file():
        raise SystemExit(f"weights not found: {mdir/'weights_fp16.pt'} (*.pt is not in git: scp it)")
    cfg = load_decode_cfg(mdir)
    size = cfg["imgsz"]
    if a.image:
        x32, src = letterbox(load_image(a.image), size), a.image
    else:
        x32, src = np.random.default_rng(0).random((1, 3, size, size), dtype=np.float32), "random noise seed 0"
    return torch, load_graph, mdir, cfg, x32, src, postprocess, decode_heads, pct


def single(a) -> dict:
    torch, load_graph, mdir, cfg, x32, src, postprocess, decode_heads, pct = setup(a)
    x16 = torch.from_numpy(x32).half()
    rep = {"model": SLUG, "input": src, "conf": a.conf, "iou": a.iou}
    ref = load_graph(mdir, "cpu", mdir / "weights_fp16.pt").float()
    with torch.no_grad():
        ref_heads = [t.numpy() for t in ref(torch.from_numpy(x32))]
        if a.cpu_baseline:
            for nt in (1, 4, 16):
                torch.set_num_threads(nt)
                ts = []
                for _ in range(15):
                    t0 = time.perf_counter(); ref(torch.from_numpy(x32)); ts.append((time.perf_counter() - t0) * 1000)
                rep[f"cpu_fp32_forward_ms_{nt}thr_p50"] = round(statistics.median(ts[3:]), 2)
            torch.set_num_threads(a.threads)
    model = load_graph(mdir, "cpu", mdir / "weights_fp16.pt")
    torch._dynamo.reset()
    comp = torch.compile(model, backend=a.backend, dynamic=False)
    t0 = time.perf_counter()
    with torch.no_grad():
        comp(x16)
    rep["compile_plus_first_run_s"] = round(time.perf_counter() - t0, 2)
    for _ in range(a.warmup):
        with torch.no_grad():
            comp(x16)
    t_dev, t_cpu = [], []
    for _ in range(a.iters):
        t0 = time.perf_counter()
        with torch.no_grad():
            out = comp(x16)
        heads = [t.detach().cpu().float().numpy() for t in out]
        t1 = time.perf_counter()
        det = postprocess(decode_heads(heads, cfg), a.conf, a.iou)
        t2 = time.perf_counter()
        t_dev.append((t1 - t0) * 1000); t_cpu.append((t2 - t1) * 1000)
    rep["timing_ms"] = {"spyre_forward_plus_copy": {"p50": round(pct(t_dev, 50), 2), "p95": round(pct(t_dev, 95), 2)},
                        "cpu_decode_nms": {"p50": round(pct(t_cpu, 50), 2), "p95": round(pct(t_cpu, 95), 2)}}
    rep["head_parity"] = {}
    for i, (r, s) in enumerate(zip(ref_heads, heads)):
        d = np.abs(r - s)
        rep["head_parity"][f"head{i}"] = {"max_abs_diff": round(float(d.max()), 4), "max_abs_ref": round(float(np.abs(r).max()), 2),
                                          "cosine": round(float((r.ravel() @ s.ravel()) / (np.linalg.norm(r) * np.linalg.norm(s) + 1e-12)), 6)}
    det_ref = postprocess(decode_heads(ref_heads, cfg), a.conf, a.iou)
    rep["n_det_spyre"], rep["n_det_cpu_fp32"] = int(len(det)), int(len(det_ref))
    rep["top_spyre"] = [[round(float(v), 2) for v in r] for r in det[:5]]
    return rep


def worker(a) -> None:
    wd = Path(f"/tmp/plate_det_cwd_{os.getpid()}_{a.tag}"); wd.mkdir(parents=True, exist_ok=True); os.chdir(wd)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(a.threads)
    torch, load_graph, mdir, cfg, x32, src, postprocess, decode_heads, pct = setup(a)
    x16 = torch.from_numpy(x32).half()
    model = load_graph(mdir, "cpu", mdir / "weights_fp16.pt")
    attempts = 0
    while True:
        attempts += 1
        try:
            torch._dynamo.reset()
            comp = torch.compile(model, backend=a.backend, dynamic=False)
            with torch.no_grad():
                for _ in range(a.warmup):
                    comp(x16)
            break
        except Exception as e:  # noqa: BLE001
            print(f"attempt {attempts}: {str(e).splitlines()[-1][:160]}", file=sys.stderr, flush=True)
            if attempts >= 3:
                raise
            time.sleep(3)
    d = Path(a.sync)
    (d / f"ready_{a.tag}").write_text(str(attempts))
    while not (d / "go").exists():
        time.sleep(0.01)
    t_go = float((d / "go").read_text())
    while time.time() < t_go:
        time.sleep(0.001)
    t_end, lat = t_go + a.seconds, []
    while True:
        t0 = time.perf_counter()
        with torch.no_grad():
            out = comp(x16)
        heads = [t.detach().cpu().float().numpy() for t in out]
        postprocess(decode_heads(heads, cfg), a.conf, a.iou)
        t1 = time.perf_counter()
        if time.time() > t_end:
            break
        lat.append((t1 - t0) * 1000)
    (d / f"res_{a.tag}.json").write_text(json.dumps({"card": a.card, "lat_ms": lat}))


def multi(a) -> dict:
    sync = Path(tempfile.mkdtemp(prefix="plate_det_"))
    cards, procs = CARDS[:a.cards], []
    for i, bdf in enumerate(cards):
        cmd = (f"cd {HERE} && " + ("" if a.no_env else f"source spyre_env.sh {bdf} >/dev/null && ") +
               f"exec python3 spyre_run_plate_det.py --worker --card {bdf} --tag {i} --sync {sync} --seconds {a.seconds} "
               f"--warmup {a.warmup} --backend {a.backend} --threads {a.threads} --conf {a.conf} --iou {a.iou}"
               + (f" --image {a.image}" if a.image else ""))
        procs.append(subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.DEVNULL, stderr=open(sync / f"err_{i}.txt", "w")))
        time.sleep(a.stagger)
    t0 = time.time()
    while len(list(sync.glob("ready_*"))) < len(cards):
        dead = [i for i, p in enumerate(procs) if p.poll() is not None]
        if dead or time.time() - t0 > a.ready_timeout:
            for p in procs:
                p.kill()
            return {"cards": len(cards), "error": "worker died or timeout",
                    "stderr_tail": {cards[i]: [l for l in (sync / f"err_{i}.txt").read_text().splitlines() if l.strip()][-3:] for i in dead}}
        time.sleep(0.2)
    (sync / "go").write_text(str(time.time() + 1.0))
    for p in procs:
        p.wait(timeout=a.seconds + 120)
    per, total = [], 0.0
    for i in range(len(cards)):
        f = sync / f"res_{i}.json"
        if not f.exists():
            per.append({"card": cards[i], "error": "no result"}); continue
        lat = sorted(json.loads(f.read_text())["lat_ms"]); fps = len(lat) / a.seconds; total += fps
        per.append({"card": cards[i], "fps": round(fps, 1), "p50_ms": round(statistics.median(lat), 2),
                    "p95_ms": round(lat[int(0.95 * (len(lat) - 1))], 2)})
    retries = {cards[i]: int((sync / f"ready_{i}").read_text()) - 1 for i in range(len(cards))
               if (sync / f"ready_{i}").exists() and int((sync / f"ready_{i}").read_text()) > 1}
    return {"cards": len(cards), "total_fps": round(total, 1), "compile_retries": retries, "per_card": per}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--card"); ap.add_argument("--tag"); ap.add_argument("--sync")
    ap.add_argument("--cards", type=int, default=0, help="0 = single card in this process; N = N cards in parallel")
    ap.add_argument("--image", default=None)
    ap.add_argument("--backend", default="sendnn")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--stagger", type=float, default=2.0)
    ap.add_argument("--ready-timeout", type=float, default=420.0)
    ap.add_argument("--cpu-baseline", action="store_true")
    ap.add_argument("--no-env", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    rep = multi(a) if a.cards else single(a)
    print(json.dumps(rep, indent=1 if not a.cards else None))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
