#!/usr/bin/env python3
"""Run the face models on an IBM Spyre card and compare them with CPU FP32.

  detect : faces_yolov5_spyre_cut or scrfd_10g_spyre_cut_<size> (--det-slug), batch 1: Spyre FP16 heads -> CPU decode + NMS
  embed  : aroface_webface12m      (batch 1/4/8) Spyre FP16 embeddings vs CPU FP32

Run inside the vllm-spyre container after `source spyre_env.sh <card>`:
    python3 spyre_run_faces.py --task both --image /workspace/spyre_compile_kit/face.jpg

Weights (`weights_fp16.pt`) are not in git: copy them next to each model.py.
Without --image the detector gets random noise: timing is valid, detection agreement is NOT meaningful.
Embedding parity uses random 112x112 inputs in [-1,1]: it measures numeric fidelity of Spyre FP16 vs CPU FP32,
not recognition accuracy.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spyre_run_yolo11m_cut import agreement, letterbox, load_image, pct, postprocess  # noqa: E402
import scrfd_decode  # noqa: E402
from yolov5_face_decode import decode_heads  # noqa: E402


def load_kit_model(kit: Path, slug: str, weights: Path | None):
    mdir = kit / "models" / slug
    w = weights or (mdir / "weights_fp16.pt")
    if not w.is_file():
        raise SystemExit(f"weights not found: {w} (copy weights_fp16.pt next to {mdir/'model.py'}; it is not in git)")
    spec = importlib.util.spec_from_file_location(f"spyre_gen_{slug}", str(mdir / "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, w


def face_dec(heads) -> np.ndarray:
    """decode_heads [1,N,16] -> [1,5,N]: cx,cy,w,h,score(obj*cls) so the shared NMS can be reused."""
    d = decode_heads(heads)[0]
    return np.concatenate([d[:, :4], (d[:, 4] * d[:, 15])[:, None]], axis=1).T[None]


def scrfd_dec(heads) -> np.ndarray:
    sc, bx, _ = scrfd_decode.decode_heads(heads)
    return scrfd_decode.to_cxcywh_score(sc, bx)


def timed_loop(fn, iters: int):
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return ts


def run_detect(a, torch, kit: Path) -> dict:
    slug = a.det_slug
    to_dec = scrfd_dec if slug.startswith("scrfd") else face_dec
    mod, w = load_kit_model(kit, slug, Path(a.det_weights) if a.det_weights else None)
    size = json.loads((kit / "models" / slug / "manifest.json").read_text(encoding="utf-8"))["inputs"][0]["shape"][2]
    if a.image:
        x32, src = letterbox(load_image(a.image), size), a.image
    else:
        x32, src = np.random.default_rng(0).random((1, 3, size, size), dtype=np.float32), "random(seed=0) -- agreement not meaningful"
    x16 = torch.from_numpy(x32).to(torch.float16)
    rep: dict = {"model": slug, "input": src, "input_size": size, "conf": a.conf, "iou": a.iou}

    ref_model = mod.load_model(weights_path=w, device="cpu").float().eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        ref_heads = [t.float().numpy() for t in ref_model(torch.from_numpy(x32))]
    rep["cpu_fp32_forward_s"] = round(time.perf_counter() - t0, 3)
    del ref_model

    model = mod.load_model(weights_path=w, device="cpu").eval()
    torch._dynamo.reset()
    compiled = torch.compile(model, backend=a.backend, dynamic=False)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = compiled(x16)
    rep["compile_plus_first_run_s"] = round(time.perf_counter() - t0, 3)
    for _ in range(a.warmup):
        with torch.no_grad():
            compiled(x16)

    t_dev, t_cpu, state = [], [], {}
    for _ in range(a.iters):
        t0 = time.perf_counter()
        with torch.no_grad():
            out = compiled(x16)
        heads = [t.detach().to("cpu").float().numpy() for t in out]
        t1 = time.perf_counter()
        det = postprocess(to_dec(heads), a.conf, a.iou)
        t2 = time.perf_counter()
        t_dev.append((t1 - t0) * 1000)
        t_cpu.append((t2 - t1) * 1000)
        state["heads"], state["det"] = heads, det
    rep["timing_ms"] = {
        "spyre_forward_plus_copy": {"p50": round(pct(t_dev, 50), 2), "p95": round(pct(t_dev, 95), 2), "mean": round(statistics.fmean(t_dev), 2)},
        "cpu_decode_nms": {"p50": round(pct(t_cpu, 50), 2), "p95": round(pct(t_cpu, 95), 2), "mean": round(statistics.fmean(t_cpu), 2)},
        "iters": a.iters, "note": "sequential batch-1, no preprocessing, no pipelining"}
    rep["head_parity"] = {}
    for i, (r, s) in enumerate(zip(ref_heads, state["heads"])):
        d = np.abs(r - s)
        rep["head_parity"][f"head{i}"] = {
            "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()), "max_abs_ref": float(np.abs(r).max()),
            "cosine": float((r.ravel() @ s.ravel()) / (np.linalg.norm(r) * np.linalg.norm(s) + 1e-12))}
    det_ref = postprocess(to_dec(ref_heads), a.conf, a.iou)
    rep["detections"] = agreement(state["det"], det_ref)
    rep["top_detections_spyre"] = [[round(float(v), 2) for v in r] for r in state["det"][:5]]
    return rep


def run_embed(a, torch, kit: Path) -> dict:
    slug = "aroface_webface12m"
    mod, w = load_kit_model(kit, slug, Path(a.emb_weights) if a.emb_weights else None)
    rng = np.random.default_rng(1)
    rep: dict = {"model": slug, "input": "random uniform [-1,1] 112x112 (numeric fidelity only)", "batches": {}}
    ref_model = mod.load_model(weights_path=w, device="cpu").float().eval()
    for b in a.batches:
        x32 = (rng.random((b, 3, 112, 112), dtype=np.float32) * 2 - 1).astype(np.float32)
        x16 = torch.from_numpy(x32).to(torch.float16)
        with torch.no_grad():
            ref = ref_model(torch.from_numpy(x32)).float().numpy()
        model = mod.load_model(weights_path=w, device="cpu").eval()
        torch._dynamo.reset()
        compiled = torch.compile(model, backend=a.backend, dynamic=False)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = compiled(x16)
        comp_s = time.perf_counter() - t0
        for _ in range(a.warmup):
            with torch.no_grad():
                compiled(x16)
        ts = []
        for _ in range(a.iters):
            t0 = time.perf_counter()
            with torch.no_grad():
                out = compiled(x16)
            emb = out.detach().to("cpu").float().numpy()
            ts.append((time.perf_counter() - t0) * 1000)
        cos = (ref * emb).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(emb, axis=1) + 1e-12)
        entry = {
            "compile_plus_first_run_s": round(comp_s, 3),
            "spyre_forward_plus_copy_ms": {"p50": round(pct(ts, 50), 2), "p95": round(pct(ts, 95), 2), "mean": round(statistics.fmean(ts), 2)},
            "images_per_s_at_p50": round(b / (pct(ts, 50) / 1000), 1),
            "cosine_spyre_vs_cpu_fp32": {"mean": float(cos.mean()), "min": float(cos.min())}}
        if b > 1:
            def cmat(e):
                n = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
                return n @ n.T
            entry["pairwise_cosine_matrix_max_abs_diff"] = float(np.abs(cmat(ref) - cmat(emb)).max())
        rep["batches"][str(b)] = entry
        print(f"embed B={b}: p50 {entry['spyre_forward_plus_copy_ms']['p50']} ms, cos min {entry['cosine_spyre_vs_cpu_fp32']['min']:.6f}")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["detect", "embed", "both"], default="both")
    ap.add_argument("--kit-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--backend", default="sendnn")
    ap.add_argument("--image", default=None, help="image containing faces (detector parity)")
    ap.add_argument("--det-slug", default="faces_yolov5_spyre_cut",
                    help="detector kit model: faces_yolov5_spyre_cut or scrfd_10g_spyre_cut_<size>")
    ap.add_argument("--det-weights", default=None)
    ap.add_argument("--emb-weights", default=None)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--out", default="results_run/faces_run.json")
    a = ap.parse_args()

    import torch
    try:
        import torch_sendnn  # noqa: F401
    except ImportError:
        print("WARNING: torch_sendnn not importable")

    kit = Path(a.kit_dir)
    report: dict = {"backend": a.backend}
    if a.task in ("detect", "both"):
        report["detect"] = run_detect(a, torch, kit)
        print(json.dumps(report["detect"], indent=2))
    if a.task in ("embed", "both"):
        report["embed"] = run_embed(a, torch, kit)
        print(json.dumps(report["embed"], indent=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
