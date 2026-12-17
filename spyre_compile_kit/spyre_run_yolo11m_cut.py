#!/usr/bin/env python3
"""Run `yolo11m_traffic_spyre_cut` on an IBM Spyre card and compare against CPU FP32.

Pipeline measured (batch 1, 640x640):
    preprocess (CPU) -> Spyre FP16 graph (torch_sendnn) -> DFL/anchor decode + NMS (CPU)
Reference: the same PyTorch module run on CPU in FP32 with the same weights and input.

Run inside the vllm-spyre container after `source spyre_env.sh <card>`:
    python3 spyre_run_yolo11m_cut.py --weights models/yolo11m_traffic_spyre_cut/weights_fp16.pt \
        --image /workspace/data/sample.jpg --out results_run/yolo11m_cut_run.json

Without --image/--input-npy a seeded random tensor is used: timing is valid, detection
agreement is NOT meaningful (random input gives no real objects).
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
from yolo11m_head_decode import decode_heads  # noqa: E402

HEAD_NAMES = ["box0", "cls0", "box1", "cls1", "box2", "cls2"]


def letterbox(img_rgb: np.ndarray, size: int = 640, pad: int = 114) -> np.ndarray:
    """img_rgb uint8 [H,W,3] -> float32 [1,3,size,size] in 0..1 (bilinear resize, centred padding)."""
    h, w = img_rgb.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    ys = (np.arange(nh) + 0.5) / r - 0.5
    xs = (np.arange(nw) + 0.5) / r - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    wy = np.clip(ys - y0, 0, 1)[:, None, None]
    wx = np.clip(xs - x0, 0, 1)[None, :, None]
    f = img_rgb.astype(np.float32)
    top = f[y0][:, x0] * (1 - wx) + f[y0][:, x1] * wx
    bot = f[y1][:, x0] * (1 - wx) + f[y1][:, x1] * wx
    res = top * (1 - wy) + bot * wy
    canvas = np.full((size, size, 3), pad, dtype=np.float32)
    top_pad, left_pad = (size - nh) // 2, (size - nw) // 2
    canvas[top_pad:top_pad + nh, left_pad:left_pad + nw] = res
    return (canvas / 255.0).transpose(2, 0, 1)[None].astype(np.float32)


def load_image(path: str) -> np.ndarray:
    try:
        import cv2  # type: ignore
        bgr = cv2.imread(path)
        if bgr is None:
            raise SystemExit(f"cannot read image: {path}")
        return bgr[:, :, ::-1].copy()
    except ImportError:
        from PIL import Image  # type: ignore
        return np.asarray(Image.open(path).convert("RGB"))


def iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a + b - inter, 1e-9)


def postprocess(dec: np.ndarray, conf: float, iou: float, max_det: int = 300) -> np.ndarray:
    """dec [1, 4+nc, A] (cx,cy,w,h,scores) -> [N,6] x1,y1,x2,y2,score,cls, per-class NMS."""
    d = dec[0]
    boxes_cxcywh, scores = d[:4].T, d[4:].T                      # [A,4], [A,nc]
    cls = scores.argmax(axis=1)
    best = scores[np.arange(len(cls)), cls]
    keep = best >= conf
    boxes_cxcywh, best, cls = boxes_cxcywh[keep], best[keep], cls[keep]
    xyxy = np.concatenate([boxes_cxcywh[:, :2] - boxes_cxcywh[:, 2:] / 2, boxes_cxcywh[:, :2] + boxes_cxcywh[:, 2:] / 2], axis=1)
    out = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        idx = idx[np.argsort(-best[idx])]
        while len(idx):
            i = idx[0]
            out.append([*xyxy[i], best[i], c])
            if len(idx) == 1:
                break
            idx = idx[1:][iou_one_to_many(xyxy[i], xyxy[idx[1:]]) < iou]
    out = np.array(out, dtype=np.float32).reshape(-1, 6)
    return out[np.argsort(-out[:, 4])][:max_det]


def agreement(a: np.ndarray, b: np.ndarray, thr: float = 0.5) -> dict:
    """Fraction of detections in `a` that have a same-class match in `b` with IoU >= thr (and vice versa)."""
    def match(x, y):
        if len(x) == 0:
            return None
        hit = 0
        for r in x:
            m = y[y[:, 5] == r[5]]
            if len(m) and iou_one_to_many(r[:4], m[:, :4]).max() >= thr:
                hit += 1
        return hit / len(x)
    return {"n_spyre": int(len(a)), "n_cpu_fp32": int(len(b)),
            "spyre_matched_in_cpu": match(a, b), "cpu_matched_in_spyre": match(b, a)}


def pct(v: list[float], q: float) -> float:
    s = sorted(v)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kit-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--slug", default="yolo11m_traffic_spyre_cut")
    ap.add_argument("--weights", default=None, help="weights_fp16.pt (default: <kit>/models/<slug>/weights_fp16.pt)")
    ap.add_argument("--backend", default="sendnn")
    ap.add_argument("--image", default=None)
    ap.add_argument("--input-npy", default=None, help="preprocessed float32 [1,3,640,640] in 0..1")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--no-cpu-ref", action="store_true", help="skip the CPU FP32 reference run")
    ap.add_argument("--out", default="results_run/yolo11m_cut_run.json")
    a = ap.parse_args()

    import torch
    try:
        import torch_sendnn  # noqa: F401
    except ImportError:
        print("WARNING: torch_sendnn not importable")

    kit = Path(a.kit_dir)
    mdir = kit / "models" / a.slug
    weights = Path(a.weights) if a.weights else mdir / "weights_fp16.pt"
    if not weights.is_file():
        raise SystemExit(f"weights not found: {weights} (copy weights_fp16.pt next to the model; it is not in git)")
    spec = importlib.util.spec_from_file_location(f"spyre_gen_{a.slug}", str(mdir / "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # ---- input -------------------------------------------------------------------------------
    if a.input_npy:
        x32 = np.load(a.input_npy).astype(np.float32)
        src = a.input_npy
    elif a.image:
        x32 = letterbox(load_image(a.image))
        src = a.image
    else:
        x32 = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
        src = "random(seed=0) -- detection agreement not meaningful"
    x16 = torch.from_numpy(x32).to(torch.float16)
    print(f"input: {src} shape={tuple(x32.shape)}")

    report: dict = {"input": src, "backend": a.backend, "weights": str(weights), "conf": a.conf, "iou": a.iou}

    # ---- CPU FP32 reference -----------------------------------------------------------------
    ref_heads = None
    if not a.no_cpu_ref:
        ref_model = mod.load_model(weights_path=weights, device="cpu").float().eval()
        t0 = time.perf_counter()
        with torch.no_grad():
            ref_out = ref_model(torch.from_numpy(x32))
        report["cpu_fp32_forward_s"] = round(time.perf_counter() - t0, 3)
        ref_heads = [t.float().numpy() for t in ref_out]
        del ref_model

    # ---- Spyre FP16 -------------------------------------------------------------------------
    model = mod.load_model(weights_path=weights, device="cpu").eval()
    torch._dynamo.reset()
    compiled = torch.compile(model, backend=a.backend, dynamic=False)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = compiled(x16)
    report["compile_plus_first_run_s"] = round(time.perf_counter() - t0, 3)
    print(f"compile + first run: {report['compile_plus_first_run_s']} s")
    for _ in range(a.warmup):
        with torch.no_grad():
            compiled(x16)

    t_dev, t_cpu = [], []
    for _ in range(a.iters):
        t0 = time.perf_counter()
        with torch.no_grad():
            out = compiled(x16)
        heads = [t.detach().to("cpu").float().numpy() for t in out]   # includes device -> host copy
        t1 = time.perf_counter()
        det = postprocess(decode_heads(heads), a.conf, a.iou)
        t2 = time.perf_counter()
        t_dev.append((t1 - t0) * 1000)
        t_cpu.append((t2 - t1) * 1000)
    report["timing_ms"] = {
        "spyre_forward_plus_copy": {"p50": round(pct(t_dev, 50), 2), "p95": round(pct(t_dev, 95), 2), "mean": round(statistics.fmean(t_dev), 2)},
        "cpu_decode_nms": {"p50": round(pct(t_cpu, 50), 2), "p95": round(pct(t_cpu, 95), 2), "mean": round(statistics.fmean(t_cpu), 2)},
        "iters": a.iters, "note": "sequential batch-1, no preprocessing, no pipelining",
    }

    # ---- parity -----------------------------------------------------------------------------
    if ref_heads is not None:
        per_head = {}
        for n, r, s in zip(HEAD_NAMES, ref_heads, heads):
            d = np.abs(r - s)
            denom = np.abs(r).max() + 1e-9
            per_head[n] = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()), "max_abs_ref": float(np.abs(r).max()),
                           "max_diff_over_max_ref": float(d.max() / denom),
                           "cosine": float((r.ravel() @ s.ravel()) / (np.linalg.norm(r) * np.linalg.norm(s) + 1e-12))}
        report["head_parity"] = per_head
        det_ref = postprocess(decode_heads(ref_heads), a.conf, a.iou)
        report["detections"] = agreement(det, det_ref)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
