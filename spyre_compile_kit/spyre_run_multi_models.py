#!/usr/bin/env python3
"""N-card parallel throughput for kit models: one process per card (private cwd), each loops
forward + device->host copy (+ CPU decode/NMS for detectors) for --seconds. Run inside the vllm-spyre container.

  --kind yolo11m  : yolo11m_traffic_spyre_cut, 640x640 batch 1, + DFL/anchor decode + NMS (CPU)
  --kind scrfd    : scrfd_10g_spyre_cut_<size> (--size 320|384|480|512), batch 1, + decode + NMS
  --kind aroface  : aroface_webface12m 112x112, --batch B, embeddings only (items/s = faces/s)
Input is seeded random noise (timing valid; decode cost is lower than with real scenes, few boxes pass the threshold)."""
from __future__ import annotations

import argparse, importlib.util, json, os, statistics, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CARDS = ["0484:80:00.0", "0483:70:00.0", "0482:60:00.0", "0481:50:00.0",
         "0485:90:00.0", "0486:a0:00.0", "0182:60:00.0", "0181:50:00.0"]


def slug_of(a):
    return {"yolo11m": "yolo11m_traffic_spyre_cut", "aroface": "aroface_webface12m"}.get(a.kind) or f"scrfd_10g_spyre_cut_{a.size}"


def setup(a):
    sys.path.insert(0, str(HERE))
    import torch
    torch.set_num_threads(a.threads)
    if a.backend == "sendnn":
        import torch_sendnn  # noqa: F401
    slug = slug_of(a)
    mdir = HERE / "models" / slug
    w = mdir / "weights_fp16.pt"
    if not w.is_file():
        raise SystemExit(f"weights not found: {w}")
    spec = importlib.util.spec_from_file_location(f"spyre_gen_{slug}", str(mdir / "model.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    shape = json.loads((mdir / "manifest.json").read_text())["inputs"][0]["shape"]
    shape = [a.batch if a.kind == "aroface" else 1] + shape[1:]
    rng = np.random.default_rng(0)
    x32 = rng.random(shape, dtype=np.float32)
    if a.kind == "aroface":
        x32 = x32 * 2 - 1
    post = None
    if a.kind == "yolo11m":
        from spyre_run_yolo11m_cut import postprocess
        from yolo11m_head_decode import decode_heads
        post = lambda heads: postprocess(decode_heads(heads), 0.25, 0.45)
    elif a.kind == "scrfd":
        import scrfd_decode
        from spyre_run_yolo11m_cut import postprocess
        def post(heads):
            sc, bx, _ = scrfd_decode.decode_heads(heads)
            return postprocess(scrfd_decode.to_cxcywh_score(sc, bx), 0.3, 0.45)
    model = mod.load_model(weights_path=w, device="cpu").eval()
    return torch, model, torch.from_numpy(x32).half(), post


def step(torch, comp, x16, post):
    with torch.no_grad():
        out = comp(x16)
    outs = out if isinstance(out, (tuple, list)) else [out]
    arrs = [t.detach().cpu().float().numpy() for t in outs]
    if post:
        post(arrs)


def compile_retry(torch, model, x16, a):
    for attempt in range(1, 4):
        try:
            torch._dynamo.reset()
            comp = torch.compile(model, backend=a.backend, dynamic=False)
            with torch.no_grad():
                for _ in range(a.warmup):
                    comp(x16)
            return comp, attempt
        except Exception as e:  # noqa: BLE001
            print(f"attempt {attempt}: {str(e).splitlines()[-1][:160]}", file=sys.stderr, flush=True)
            if attempt == 3:
                raise
            time.sleep(3)


def worker(a) -> None:
    wd = Path(f"/tmp/multi_cwd_{os.getpid()}_{a.tag}"); wd.mkdir(parents=True, exist_ok=True); os.chdir(wd)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(a.threads)
    torch, model, x16, post = setup(a)
    comp, attempts = compile_retry(torch, model, x16, a)
    d = Path(a.sync); (d / f"ready_{a.tag}").write_text(str(attempts))
    while not (d / "go").exists():
        time.sleep(0.01)
    t_go = float((d / "go").read_text())
    while time.time() < t_go:
        time.sleep(0.001)
    t_end, lat = t_go + a.seconds, []
    while True:
        t0 = time.perf_counter(); step(torch, comp, x16, post); t1 = time.perf_counter()
        if time.time() > t_end:
            break
        lat.append((t1 - t0) * 1000)
    (d / f"res_{a.tag}.json").write_text(json.dumps({"lat_ms": lat}))


def single_timing(a) -> dict:
    torch, model, x16, post = setup(a)
    comp, _ = compile_retry(torch, model, x16, a)
    ts = []
    for _ in range(a.iters):
        t0 = time.perf_counter(); step(torch, comp, x16, post); ts.append((time.perf_counter() - t0) * 1000)
    return {"kind": a.kind, "slug": slug_of(a), "batch": x16.shape[0], "p50_ms": round(statistics.median(ts), 2)}


def multi(a) -> dict:
    sync = Path(tempfile.mkdtemp(prefix="multi_"))
    cards, procs = CARDS[:a.cards], []
    for i, bdf in enumerate(cards):
        cmd = (f"cd {HERE} && source spyre_env.sh {bdf} >/dev/null && exec python3 spyre_run_multi_models.py --worker --tag {i} --sync {sync} "
               f"--kind {a.kind} --size {a.size} --batch {a.batch} --seconds {a.seconds} --warmup {a.warmup} --threads {a.threads} --backend {a.backend}")
        procs.append(subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.DEVNULL, stderr=open(sync / f"err_{i}.txt", "w")))
        time.sleep(a.stagger)
    t0 = time.time()
    while len(list(sync.glob("ready_*"))) < len(cards):
        dead = [i for i, p in enumerate(procs) if p.poll() is not None]
        if dead or time.time() - t0 > a.ready_timeout:
            for p in procs:
                p.kill()
            return {"error": "worker died or timeout", "stderr_tail": {cards[i]: [l for l in (sync / f"err_{i}.txt").read_text().splitlines() if l.strip()][-3:] for i in dead}}
        time.sleep(0.2)
    (sync / "go").write_text(str(time.time() + 1.0))
    for p in procs:
        p.wait(timeout=a.seconds + 180)
    items = a.batch if a.kind == "aroface" else 1
    per, total = [], 0.0
    for i in range(len(cards)):
        f = sync / f"res_{i}.json"
        if not f.exists():
            per.append({"card": cards[i], "error": "no result"}); continue
        lat = sorted(json.loads(f.read_text())["lat_ms"]); r = len(lat) * items / a.seconds; total += r
        per.append({"card": cards[i], "items_per_s": round(r, 1), "p50_ms": round(statistics.median(lat), 2), "p95_ms": round(lat[int(0.95 * (len(lat) - 1))], 2)})
    return {"kind": a.kind, "slug": slug_of(a), "batch": items, "cards": len(cards), "total_items_per_s": round(total, 1), "per_card": per}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["yolo11m", "scrfd", "aroface"], required=True)
    ap.add_argument("--size", type=int, default=512); ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--cards", type=int, default=0, help="0 = single card in this process")
    ap.add_argument("--worker", action="store_true"); ap.add_argument("--tag"); ap.add_argument("--sync")
    ap.add_argument("--backend", default="sendnn"); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=5); ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--seconds", type=float, default=20.0); ap.add_argument("--stagger", type=float, default=2.0)
    ap.add_argument("--ready-timeout", type=float, default=600.0)
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    print(json.dumps(multi(a) if a.cards else single_timing(a), indent=None))


if __name__ == "__main__":
    main()
