#!/usr/bin/env python3
"""RT-DETRv2-R18 (COCO 80 classes, 300 queries) split across Spyre + CPU. Run inside the vllm-spyre container.

  Spyre : backbone ResNet18-vd + AIFI (self-attention rewritten as per-head 2D matmuls) + CCFM -> 3 feature maps
          [1,256,80,80] [1,256,40,40] [1,256,20,20]  (kit model rtdetrv2_r18_enc3)
  CPU   : decoder (enc heads, TopK, 3 deformable-attention layers, GridSample) = models/rtdetrv2_r18_enc3/decoder_cut.onnx via onnxruntime
          (skipped with a message if onnxruntime is not installed; --no-decoder to time Spyre only)

  single card : compile, timing, feature-map parity vs CPU FP32, detections (spyre-split vs CPU-reference-decoder on CPU features)
  --cards N   : N processes (one per card, private cwd), loop forward+copy(+decode) for --seconds; frames/s per card and total.
Input: --image (resized to 640x640, RGB, /255) or random noise (parity meaningful, detections are not)."""
from __future__ import annotations

import argparse, json, os, statistics, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SLUG = "rtdetrv2_r18_enc3"
CARDS = ["0484:80:00.0", "0483:70:00.0", "0482:60:00.0", "0481:50:00.0",
         "0485:90:00.0", "0486:a0:00.0", "0182:60:00.0", "0181:50:00.0"]
FEATS = ["/model/encoder/fpn_blocks.1/conv3/act/Mul_output_0", "/model/encoder/pan_blocks.0/conv3/act/Mul_output_0",
         "/model/encoder/pan_blocks.1/conv3/act/Mul_output_0"]


def pct(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


def load_input(image):
    if image:
        from PIL import Image
        im = Image.open(image).convert("RGB").resize((640, 640), Image.BILINEAR)
        return np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0, image
    return np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32), "random noise seed 0"


def make_decoder(a):
    if a.no_decoder:
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed: decoder skipped", file=sys.stderr); return None
    so = ort.SessionOptions(); so.intra_op_num_threads = a.dec_threads; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(HERE / "models" / SLUG / "decoder_cut.onnx"), so, providers=["CPUExecutionProvider"])
    return lambda feats: sess.run(None, dict(zip(FEATS, feats)))


def setup(a):
    sys.path.insert(0, str(HERE))
    import torch
    torch.set_num_threads(a.threads)
    if a.backend == "sendnn":
        import torch_sendnn  # noqa: F401
    import onnx_torch
    mdir = HERE / "models" / SLUG
    if not (mdir / "weights_fp16.pt").is_file():
        raise SystemExit(f"weights not found: {mdir/'weights_fp16.pt'} (*.pt is not in git: scp it)")
    x32, src = load_input(a.image)
    return torch, onnx_torch, mdir, x32, src


def dets(logits, boxes, th):
    p = 1 / (1 + np.exp(-logits[0])); s = p.max(1); c = p.argmax(1); k = s > th
    return sorted([(int(ci), round(float(si), 3), [round(float(v), 3) for v in bi]) for ci, si, bi in zip(c[k], s[k], boxes[0][k])], key=lambda t: -t[1])


SPLIT = (55, 99)   # nodes [0,55) backbone+input_proj on Spyre, [55,99) AIFI self-attention on CPU, [99,end) CCFM on Spyre


class Pipe:
    """Spyre part A -> CPU AIFI (fp32) -> Spyre part C. Returns the 3 feature maps as float32 numpy arrays."""

    def __init__(self, torch, onnx_torch, mdir, a):
        self.torch = torch
        w = mdir / "weights_fp16.pt"
        self.A = onnx_torch.make_segment(mdir, 0, SPLIT[0], w).eval()
        self.B = onnx_torch.make_segment(mdir, SPLIT[0], SPLIT[1], w).float().eval()
        n = len(onnx_torch.load_graph(mdir, "cpu", w).nodes)
        self.C = onnx_torch.make_segment(mdir, SPLIT[1], n, w).eval()
        torch._dynamo.reset()
        self.cA = torch.compile(self.A, backend=a.backend, dynamic=False)
        self.cC = torch.compile(self.C, backend=a.backend, dynamic=False)
        self.t = {}

    # The three stages separately, for software pipelining across frames (bench_server --overlap 2). Spyre is called only by run_a / run_c,
    # which the caller must run on ONE thread; run_b is pure CPU and may run on another thread.
    def run_a(self, x16):
        with self.torch.no_grad():
            oa = self.cA(x16)
            return {k: v.detach().cpu() for k, v in zip(self.A.output_names, oa)}

    def run_b(self, env):
        with self.torch.no_grad():
            ob = self.B(*[env[k].float() for k in self.B.input_names])
        env.update({k: v for k, v in zip(self.B.output_names, ob)})

    def run_c(self, env):
        with self.torch.no_grad():
            oc = self.cC(*[env[k].half().contiguous() for k in self.C.input_names])
            return [t.detach().cpu().float().numpy() for t in oc]

    def __call__(self, x16):
        torch = self.torch
        t0 = time.perf_counter()
        oa = self.cA(x16)
        env = {k: v.detach().cpu() for k, v in zip(self.A.output_names, oa)}
        t1 = time.perf_counter()
        ob = self.B(*[env[k].float() for k in self.B.input_names])
        env.update({k: v for k, v in zip(self.B.output_names, ob)})
        t2 = time.perf_counter()
        oc = self.cC(*[env[k].half().contiguous() for k in self.C.input_names])
        res = [t.detach().cpu().float().numpy() for t in oc]
        t3 = time.perf_counter()
        self.t = {"spyre_A": (t1 - t0) * 1000, "cpu_aifi": (t2 - t1) * 1000, "spyre_C": (t3 - t2) * 1000}
        return res


def single(a) -> dict:
    torch, onnx_torch, mdir, x32, src = setup(a)
    x16 = torch.from_numpy(x32).half()
    rep = {"model": SLUG, "input": src}
    ref = onnx_torch.load_graph(mdir, "cpu", mdir / "weights_fp16.pt").float().eval()
    with torch.no_grad():
        ref_f = [t.numpy() for t in ref(torch.from_numpy(x32))]
        if a.cpu_baseline:
            for nt in (1, 4, 16):
                torch.set_num_threads(nt); ts = []
                for _ in range(8):
                    t0 = time.perf_counter(); ref(torch.from_numpy(x32)); ts.append((time.perf_counter() - t0) * 1000)
                rep[f"cpu_fp32_encoder_ms_{nt}thr_p50"] = round(statistics.median(ts[2:]), 1)
            torch.set_num_threads(a.threads)
    comp = Pipe(torch, onnx_torch, mdir, a)
    t0 = time.perf_counter()
    with torch.no_grad():
        comp(x16)
    rep["compile_plus_first_run_s"] = round(time.perf_counter() - t0, 1)
    for _ in range(a.warmup):
        with torch.no_grad():
            comp(x16)
    dec = make_decoder(a)
    t_dev, t_dec, stages = [], [], {"spyre_A": [], "cpu_aifi": [], "spyre_C": []}
    for _ in range(a.iters):
        t0 = time.perf_counter()
        with torch.no_grad():
            feats = comp(x16)
        for k in stages:
            stages[k].append(comp.t[k])
        t1 = time.perf_counter()
        res = dec(feats) if dec else None
        t2 = time.perf_counter()
        t_dev.append((t1 - t0) * 1000); t_dec.append((t2 - t1) * 1000)
    rep["timing_ms"] = {"encoder_total_A_aifi_C": {"p50": round(pct(t_dev, 50), 2), "p95": round(pct(t_dev, 95), 2)},
                        **{k: {"p50": round(pct(v, 50), 2)} for k, v in stages.items()}}
    if dec:
        rep["timing_ms"]["cpu_decoder_onnxruntime"] = {"p50": round(pct(t_dec, 50), 2), "p95": round(pct(t_dec, 95), 2), "threads": a.dec_threads}
    rep["feature_parity"] = {}
    for n, r, s in zip(("p3_80x80", "p4_40x40", "p5_20x20"), ref_f, feats):
        d = np.abs(r - s)
        rep["feature_parity"][n] = {"max_abs_diff": round(float(d.max()), 4), "max_abs_ref": round(float(np.abs(r).max()), 2),
                                    "cosine": round(float((r.ravel() @ s.ravel()) / (np.linalg.norm(r) * np.linalg.norm(s) + 1e-12)), 6)}
    if dec:
        ref_res, sp_res = dec(ref_f), res
        d_ref, d_sp = dets(ref_res[0], ref_res[1], a.conf), dets(sp_res[0], sp_res[1], a.conf)
        rep["n_det_cpu_fp32"], rep["n_det_spyre"] = len(d_ref), len(d_sp)
        rep["top_spyre"] = d_sp[:6]; rep["top_cpu_fp32"] = d_ref[:6]
    return rep


def worker(a) -> None:
    wd = Path(f"/tmp/rtdetr_cwd_{os.getpid()}_{a.tag}"); wd.mkdir(parents=True, exist_ok=True); os.chdir(wd)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(a.threads)
    torch, onnx_torch, mdir, x32, src = setup(a)
    x16 = torch.from_numpy(x32).half()
    attempts = 0
    while True:
        attempts += 1
        try:
            comp = Pipe(torch, onnx_torch, mdir, a)
            with torch.no_grad():
                for _ in range(a.warmup):
                    comp(x16)
            break
        except Exception as e:  # noqa: BLE001
            print(f"attempt {attempts}: {str(e).splitlines()[-1][:160]}", file=sys.stderr, flush=True)
            if attempts >= 3:
                raise
            time.sleep(3)
    dec = make_decoder(a)
    d = Path(a.sync); (d / f"ready_{a.tag}").write_text(str(attempts))
    while not (d / "go").exists():
        time.sleep(0.01)
    t_go = float((d / "go").read_text())
    while time.time() < t_go:
        time.sleep(0.001)
    t_end, lat = t_go + a.seconds, []
    while True:
        t0 = time.perf_counter()
        with torch.no_grad():
            feats = comp(x16)
        if dec:
            dec(feats)
        t1 = time.perf_counter()
        if time.time() > t_end:
            break
        lat.append((t1 - t0) * 1000)
    (d / f"res_{a.tag}.json").write_text(json.dumps({"card": a.card, "lat_ms": lat}))


def multi(a) -> dict:
    sync = Path(tempfile.mkdtemp(prefix="rtdetr_"))
    cards, procs = CARDS[:a.cards], []
    for i, bdf in enumerate(cards):
        cmd = (f"cd {HERE} && " + ("" if a.no_env else f"source spyre_env.sh {bdf} >/dev/null && ") +
               f"exec python3 spyre_run_rtdetr.py --worker --card {bdf} --tag {i} --sync {sync} --seconds {a.seconds} "
               f"--warmup {a.warmup} --backend {a.backend} --threads {a.threads} --dec-threads {a.dec_threads} --conf {a.conf}"
               + (" --no-decoder" if a.no_decoder else "") + (f" --image {a.image}" if a.image else ""))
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
        p.wait(timeout=a.seconds + 180)
    per, total = [], 0.0
    for i in range(len(cards)):
        f = sync / f"res_{i}.json"
        if not f.exists():
            per.append({"card": cards[i], "error": "no result"}); continue
        lat = sorted(json.loads(f.read_text())["lat_ms"]); fps = len(lat) / a.seconds; total += fps
        per.append({"card": cards[i], "fps": round(fps, 1), "p50_ms": round(statistics.median(lat), 2), "p95_ms": round(lat[int(0.95 * (len(lat) - 1))], 2)})
    return {"cards": len(cards), "decoder": not a.no_decoder, "total_fps": round(total, 1), "per_card": per}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--card"); ap.add_argument("--tag"); ap.add_argument("--sync")
    ap.add_argument("--cards", type=int, default=0)
    ap.add_argument("--image", default=None)
    ap.add_argument("--backend", default="sendnn")
    ap.add_argument("--threads", type=int, default=2, help="torch threads (Spyre host side / CPU reference)")
    ap.add_argument("--dec-threads", type=int, default=4, help="onnxruntime threads for the CPU decoder")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--stagger", type=float, default=2.0)
    ap.add_argument("--ready-timeout", type=float, default=600.0)
    ap.add_argument("--cpu-baseline", action="store_true")
    ap.add_argument("--no-decoder", action="store_true")
    ap.add_argument("--no-env", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    rep = multi(a) if a.cards else single(a)
    print(json.dumps(rep, indent=1 if not a.cards else None))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
