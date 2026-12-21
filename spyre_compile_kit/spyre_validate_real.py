#!/usr/bin/env python3
"""Accuracy gate on REAL frames (GĐ1 of the PoC plan): Spyre FP16 vs CPU FP32 for the same weights, on your images.

Models (run inside the vllm-spyre container after `source spyre_env.sh <card>`):
  yolo11m : yolo11m_traffic_spyre_cut 640   per image: head cosine + detection match (IoU>=0.5, same class)
  scrfd   : scrfd_10g_spyre_cut_<size>      per image: head cosine + face-box match
  aroface : aroface_webface12m 112x112      crops of the CPU-SCRFD faces: embedding cosine + nearest-neighbour agreement

  python3 spyre_validate_real.py --images /workspace/spyre_compile_kit/frames --models yolo11m scrfd aroface \
      --out results_run/validate_real.json

Frames: any dir of jpg/png (e.g. `ffmpeg -i cam.mp4 -vf fps=1 frames/f_%04d.jpg`). Gates (plan §5) are printed as PASS/FAIL:
class-head cosine >= 0.999, mean IoU of matched boxes >= 0.98 (box heads are reported, not gated on raw cosine),
detection match >= 98%, face match >= 99%.

This validates Spyre against CPU FP32 of the SAME weights; it does not measure absolute mAP/recognition accuracy
(no ground truth). Weights `weights_fp16.pt` are not in git. Face crops are plain box crops (no landmark alignment), so
aroface here tests numeric fidelity and neighbour-ranking consistency, not recognition accuracy.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from spyre_run_yolo11m_cut import iou_one_to_many, letterbox, load_image, postprocess  # noqa: E402
from yolo11m_head_decode import decode_heads as yolo_decode  # noqa: E402
import scrfd_decode  # noqa: E402

# Class order of yolo11m_traffic (read from the .pt checkpoint `names`: Car, Motorcycle, Primitive_Vehicle, person)
YOLO_CLASSES = ["Car", "Motorcycle", "Primitive_Vehicle", "person"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(path: str, limit: int) -> list[Path]:
    p = Path(path)
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"no images in {path}")
    if limit and len(files) > limit:
        step = len(files) / limit
        files = [files[int(i * step)] for i in range(limit)]
    return files


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def load_pair(torch, slug: str, backend: str, x16: "torch.Tensor"):
    """-> (cpu_fp32_model, spyre_compiled_model). Compile retried (known intermittent failures)."""
    mdir = HERE / "models" / slug
    w = mdir / "weights_fp16.pt"
    if not w.is_file():
        raise SystemExit(f"weights not found: {w}")
    spec = importlib.util.spec_from_file_location(f"spyre_gen_{slug}", str(mdir / "model.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    ref = mod.load_model(weights_path=w, device="cpu").float().eval()
    model = mod.load_model(weights_path=w, device="cpu").eval()
    for attempt in range(1, 4):
        try:
            torch._dynamo.reset()
            comp = torch.compile(model, backend=backend, dynamic=False)
            with torch.no_grad():
                comp(x16)
            return ref, comp
        except Exception as e:  # noqa: BLE001
            print(f"  compile attempt {attempt}: {str(e).splitlines()[-1][:140]}", file=sys.stderr, flush=True)
            if attempt == 3:
                raise
            time.sleep(3)


def to_list(out) -> list:
    return list(out) if isinstance(out, (tuple, list)) else [out]


def lb_info(h: int, w: int, size: int) -> tuple[float, int, int]:
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    return r, (size - nw) // 2, (size - nh) // 2


def match_stats(a: np.ndarray, b: np.ndarray, thr: float = 0.5, by_class: bool = True) -> tuple[int, int]:
    """(# rows of a matched in b, len(a))."""
    hit = 0
    for r in a:
        m = b[b[:, 5] == r[5]] if by_class else b
        if len(m) and iou_one_to_many(r[:4], m[:, :4]).max() >= thr:
            hit += 1
    return hit, len(a)


def matched_ious(a: np.ndarray, b: np.ndarray, by_class: bool) -> list[float]:
    """For each row of a, the best IoU against b (same class if by_class) when that IoU >= 0.5."""
    out = []
    for r in a:
        m = b[b[:, 5] == r[5]] if by_class else b
        if len(m):
            v = float(iou_one_to_many(r[:4], m[:, :4]).max())
            if v >= 0.5:
                out.append(v)
    return out


def validate_detector(torch, a, files: list[Path], kind: str) -> tuple[dict, list]:
    if kind == "yolo11m":
        slug, size, conf = "yolo11m_traffic_spyre_cut", 640, a.conf_yolo
        dec = lambda heads: yolo_decode(heads)
    else:
        slug, size, conf = f"scrfd_10g_spyre_cut_{a.scrfd_size}", a.scrfd_size, a.conf_face
        dec = lambda heads: scrfd_decode.to_cxcywh_score(*scrfd_decode.decode_heads(heads)[:2])
    norm = "unit"
    imgs = [load_image(str(f)) for f in files]

    def prep(img, norm_mode):
        x = letterbox(img, size)
        if kind == "scrfd" and norm_mode == "insightface":
            x = (x * 255.0 - 127.5) / 128.0
        return x.astype(np.float32)

    x0 = prep(imgs[0], "unit")
    print("  compiling for Spyre (first compile takes minutes)...", flush=True)
    ref, comp = load_pair(torch, slug, a.backend, torch.from_numpy(x0).half().contiguous())
    if kind == "scrfd":
        if a.scrfd_norm == "auto":
            best = {}
            for mode in ("unit", "insightface"):
                n = 0
                for img in imgs[: min(5, len(imgs))]:
                    with torch.no_grad():
                        heads = [t.float().numpy() for t in to_list(ref(torch.from_numpy(prep(img, mode))))]
                    n += len(postprocess(dec(heads), conf, a.iou))
                best[mode] = n
            norm = max(best, key=best.get)
            print(f"  scrfd input normalisation auto -> {norm} (CPU detections on first frames: {best})", flush=True)
        else:
            norm = a.scrfd_norm

    # head roles: class-score heads are gated on cosine; box/kps regression heads are reported and gated via box IoU
    is_cls = (lambda i: i in (1, 3, 5)) if kind == "yolo11m" else (lambda i: i % 3 == 0)
    ious: list[float] = []
    frames_below = 0
    cos_min, cos_sum, cos_n = {}, {}, {}
    hit_s = tot_s = hit_c = tot_c = 0
    worst, faces = [], []
    per_cls: dict = {}   # class id -> [cpu_n, spyre_n, cpu_found_in_spyre, spyre_found_in_cpu]
    t_start = time.time()
    for k, (f, img) in enumerate(zip(files, imgs)):
        if k % 10 == 0:
            print(f"  frame {k}/{len(files)}  ({time.time() - t_start:.0f}s)", flush=True)
        x32 = prep(img, norm)
        with torch.no_grad():
            r_heads = [t.float().numpy() for t in to_list(ref(torch.from_numpy(x32)))]
            s_heads = [t.detach().to("cpu").float().numpy() for t in to_list(comp(torch.from_numpy(x32).half().contiguous()))]
        for i, (r, s) in enumerate(zip(r_heads, s_heads)):
            c = cosine(r, s)
            cos_min[i] = min(cos_min.get(i, 1.0), c); cos_sum[i] = cos_sum.get(i, 0.0) + c; cos_n[i] = cos_n.get(i, 0) + 1
        frames_below += int(any(cosine(r, s) < a.gate_cos for r, s in zip(r_heads, s_heads)))
        det_r = postprocess(dec(r_heads), conf, a.iou)
        det_s = postprocess(dec(s_heads), conf, a.iou)
        h1, t1 = match_stats(det_s, det_r, by_class=(kind == "yolo11m"))
        h2, t2 = match_stats(det_r, det_s, by_class=(kind == "yolo11m"))
        ious += matched_ious(det_r, det_s, by_class=(kind == "yolo11m"))
        hit_s += h1; tot_s += t1; hit_c += h2; tot_c += t2
        if kind == "yolo11m":
            for c in set(det_r[:, 5].astype(int)) | set(det_s[:, 5].astype(int)):
                dr, ds = det_r[det_r[:, 5] == c], det_s[det_s[:, 5] == c]
                row = per_cls.setdefault(int(c), [0, 0, 0, 0])
                row[0] += len(dr); row[1] += len(ds)
                row[2] += match_stats(dr, ds)[0]; row[3] += match_stats(ds, dr)[0]
        worst.append({"image": f.name, "n_cpu": int(t2), "n_spyre": int(t1), "cpu_found_in_spyre": h2,
                      "min_head_cos": round(min(cosine(r, s) for r, s in zip(r_heads, s_heads)), 6)})
        if kind == "scrfd":
            r, left, top = lb_info(img.shape[0], img.shape[1], size)
            for d in det_r:
                x1, y1, x2, y2 = (d[0] - left) / r, (d[1] - top) / r, (d[2] - left) / r, (d[3] - top) / r
                faces.append((img, (x1, y1, x2, y2)))
    worst.sort(key=lambda w: (w["cpu_found_in_spyre"] / max(w["n_cpu"], 1), w["min_head_cos"]))
    rep = {
        "model": slug, "images": len(files), "input_norm": norm if kind == "scrfd" else "0..1 letterbox",
        "head_cosine_min": {str(i): round(v, 6) for i, v in cos_min.items()},
        "head_cosine_mean": {str(i): round(cos_sum[i] / cos_n[i], 6) for i in cos_sum},
        "detections": {"cpu_total": tot_c, "spyre_total": tot_s,
                       "cpu_found_in_spyre": round(hit_c / tot_c, 4) if tot_c else None,
                       "spyre_found_in_cpu": round(hit_s / tot_s, 4) if tot_s else None},
        "worst_images": worst[:5],
        "head_roles": {str(i): ("class" if is_cls(i) else "box/regression") for i in cos_min},
        "frames_with_any_head_cos_below_gate": frames_below,
    }
    if ious:
        iv = np.array(ious)
        rep["box_iou_cpu_vs_spyre"] = {"matched": len(iv), "mean": round(float(iv.mean()), 4),
                                        "p5": round(float(np.percentile(iv, 5)), 4), "min": round(float(iv.min()), 4)}
    if per_cls:
        rep["per_class"] = {(YOLO_CLASSES[c] if c < len(YOLO_CLASSES) else str(c)): {
            "cpu": r[0], "spyre": r[1], "cpu_found_in_spyre": r[2], "spyre_found_in_cpu": r[3]} for c, r in sorted(per_cls.items())}
        print("  per class (cpu / spyre / cpu found in spyre / spyre found in cpu):", flush=True)
        for name, v in rep["per_class"].items():
            print(f"    {name:18s} {v['cpu']:4d} / {v['spyre']:4d} / {v['cpu_found_in_spyre']:4d} / {v['spyre_found_in_cpu']:4d}", flush=True)
    gate = a.gate_det if kind == "yolo11m" else a.gate_face
    rep["gates"] = {
        f"class_head_cosine_min>={a.gate_cos}": "PASS" if min(v for i, v in cos_min.items() if is_cls(i)) >= a.gate_cos else "FAIL",
        f"box_iou_mean>={a.gate_iou}": ("n/a (no matched detections)" if not ious else
                                         "PASS" if float(np.mean(ious)) >= a.gate_iou else "FAIL"),
        f"cpu_found_in_spyre>={gate}": ("n/a (no CPU detections: use frames with objects)" if not tot_c else
                                         "PASS" if hit_c / tot_c >= gate else "FAIL"),
    }
    return rep, faces


def validate_aroface(torch, a, faces: list) -> dict:
    if len(faces) < 2:
        return {"error": f"need >=2 face crops, got {len(faces)} (run `scrfd` on frames containing faces)"}
    crops = []
    for img, (x1, y1, x2, y2) in faces[: a.max_faces]:
        h, w = img.shape[:2]
        cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 1.15
        bx1, by1, bx2, by2 = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0)), int(min(cx + s / 2, w)), int(min(cy + s / 2, h))
        if bx2 - bx1 < 8 or by2 - by1 < 8:
            continue
        from PIL import Image
        c = Image.fromarray(img[by1:by2, bx1:bx2]).resize((112, 112), Image.BILINEAR)
        crops.append((np.asarray(c, dtype=np.float32).transpose(2, 0, 1) - 127.5) / 127.5)
    B = a.face_batch
    n = (len(crops) // B) * B or len(crops)
    crops = np.stack(crops[:max(n, 1)]).astype(np.float32)
    pad = (-len(crops)) % B
    if pad:
        crops = np.concatenate([crops, np.repeat(crops[-1:], pad, axis=0)])
    ref, comp = load_pair(torch, "aroface_webface12m", a.backend, torch.from_numpy(crops[:B]).half().contiguous())
    er, es = [], []
    for i in range(0, len(crops), B):
        x = torch.from_numpy(crops[i:i + B])
        with torch.no_grad():
            er.append(ref(x).float().numpy())
            es.append(comp(x.half().contiguous()).detach().to("cpu").float().numpy())
    er, es = np.concatenate(er)[: len(crops) - pad], np.concatenate(es)[: len(crops) - pad]
    cos = (er * es).sum(1) / (np.linalg.norm(er, axis=1) * np.linalg.norm(es, axis=1) + 1e-12)
    nr = er / (np.linalg.norm(er, axis=1, keepdims=True) + 1e-12)
    ns = es / (np.linalg.norm(es, axis=1, keepdims=True) + 1e-12)
    sim_r, sim_s = nr @ nr.T, ns @ ns.T
    np.fill_diagonal(sim_r, -2); np.fill_diagonal(sim_s, -2)
    nn_agree = float((sim_r.argmax(1) == sim_s.argmax(1)).mean())
    off = ~np.eye(len(nr), dtype=bool)
    rep = {"model": "aroface_webface12m", "crops": int(len(nr)), "batch": B,
           "embedding_cosine": {"min": round(float(cos.min()), 6), "mean": round(float(cos.mean()), 6)},
           "similarity_matrix_max_abs_diff": round(float(np.abs(sim_r - sim_s)[off].max()), 6),
           "nearest_neighbour_agreement": round(nn_agree, 4)}
    rep["gates"] = {f"embedding_cos_min>={a.gate_cos}": "PASS" if cos.min() >= a.gate_cos else "FAIL",
                    f"nn_agreement>={a.gate_face}": "PASS" if nn_agree >= a.gate_face else "FAIL"}
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="image file or directory of real frames")
    ap.add_argument("--models", nargs="+", choices=["yolo11m", "scrfd", "aroface"], default=["yolo11m", "scrfd", "aroface"])
    ap.add_argument("--limit", type=int, default=100, help="max frames (evenly sampled)")
    ap.add_argument("--backend", default="sendnn")
    ap.add_argument("--scrfd-size", type=int, default=512)
    ap.add_argument("--scrfd-norm", choices=["auto", "unit", "insightface"], default="auto",
                    help="unit: x/255; insightface: (x-127.5)/128; auto: pick the one giving more CPU detections")
    ap.add_argument("--conf-yolo", type=float, default=0.25)
    ap.add_argument("--conf-face", type=float, default=0.5)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--face-batch", type=int, default=8)
    ap.add_argument("--max-faces", type=int, default=64)
    ap.add_argument("--gate-cos", type=float, default=0.999, help="cosine gate for class-score heads / embeddings")
    ap.add_argument("--gate-iou", type=float, default=0.98, help="mean IoU between matched CPU and Spyre boxes (proposed, PO to confirm)")
    ap.add_argument("--gate-det", type=float, default=0.98)
    ap.add_argument("--gate-face", type=float, default=0.99)
    ap.add_argument("--out", default="results_run/validate_real.json")
    a = ap.parse_args()

    import torch
    try:
        import torch_sendnn  # noqa: F401
    except ImportError:
        print("WARNING: torch_sendnn not importable")
    files = list_images(a.images, a.limit)
    print(f"{len(files)} frame(s) from {a.images}", flush=True)
    report: dict = {"images_dir": a.images, "frames": len(files), "backend": a.backend, "models": {}}
    faces: list = []
    order = [m for m in ("yolo11m", "scrfd", "aroface") if m in a.models]
    if "aroface" in order and "scrfd" not in order:
        order.insert(order.index("aroface"), "scrfd")  # needs face crops; reported anyway
    for m in order:
        print(f"== {m}", flush=True)
        t0 = time.time()
        if m == "aroface":
            rep = validate_aroface(torch, a, faces)
        else:
            rep, fc = validate_detector(torch, a, files, m)
            faces = fc if m == "scrfd" else faces
        rep["wall_s"] = round(time.time() - t0, 1)
        report["models"][m] = rep
        print(json.dumps(rep, indent=2), flush=True)
    fails = [f"{m}:{k}" for m, r in report["models"].items() for k, v in (r.get("gates") or {}).items() if v == "FAIL"]
    report["overall"] = "PASS" if not fails else "FAIL: " + ", ".join(fails)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"overall: {report['overall']}  (saved {a.out})")


if __name__ == "__main__":
    main()
