#!/usr/bin/env python3
"""Accuracy gate on REAL frames (GĐ1 of the PoC plan): Spyre FP16 vs CPU FP32 for the same weights, on your images.

Models (run inside the vllm-spyre container after `source spyre_env.sh <card>`):
  yolo11m : yolo11m_traffic_spyre_cut 640   per image: head cosine + detection match (IoU>=0.5, same class)
  scrfd   : scrfd_10g_spyre_cut_<size>      per image: head cosine + face-box match
  aroface : aroface_webface12m 112x112      crops of the CPU-SCRFD faces: embedding cosine + nearest-neighbour agreement
  plate   : plate_yolov5n_640               on vehicle crops (CPU-yolo11m boxes, so yolo11m runs first): head cosine, plate-box match + IoU
  ocr     : plate_ocr_v5 (Spyre encoder + CPU decoder) vs CPU FP32 whole graph, on the plate crops found by the CPU plate detector:
            token-sequence exact match (class 32 = padding dropped) and per-position accuracy. --charset maps class ids to text.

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
from yolov5_decode import decode_heads as yolov5_decode, load_decode_cfg  # noqa: E402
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


def load_gt(label_dir: Path, f: Path, h: int, w: int) -> np.ndarray:
    """YOLO txt (class cx cy w h, normalised) -> [M,5] x1,y1,x2,y2,cls in pixels. Missing file = no objects."""
    t = Path(label_dir) / (f.stem + ".txt")
    rows = []
    if t.is_file():
        for line in t.read_text().splitlines():
            v = line.split()
            if len(v) >= 5:
                c, cx, cy, bw, bh = int(float(v[0])), *(float(x) for x in v[1:5])
                rows.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, c])
    return np.array(rows, dtype=np.float32).reshape(-1, 5)


def _match_image(pred: np.ndarray, gt: np.ndarray, thr: float):
    """Greedy matching in descending score; returns scores and tp flags of pred sorted by score (desc)."""
    order = np.argsort(-pred[:, 4])
    tp = np.zeros(len(order), dtype=bool)
    used = np.zeros(len(gt), dtype=bool)
    for k, i in enumerate(order):
        if not len(gt):
            break
        ious = iou_one_to_many(pred[i, :4], gt[:, :4])
        ious[used] = -1
        j = int(ious.argmax())
        if ious[j] >= thr:
            tp[k] = True; used[j] = True
    return pred[order, 4], tp


def det_metrics(preds: list, gts: list, ncls: int, conf: float, names: list[str] | None = None) -> dict:
    """preds[i]: [N,6] (x1,y1,x2,y2,score,cls) low-confidence detections; gts[i]: [M,5].
    Per class: AP@0.5 and AP@0.5:0.95 (COCO 101-point), plus precision/recall/F1 at score>=conf, IoU 0.5."""
    thrs = np.arange(0.5, 0.96, 0.05)
    out: dict = {}
    for c in range(ncls):
        key = names[c] if names else str(c)
        n_gt = int(sum((g[:, 4] == c).sum() for g in gts))
        n_pred = int(sum((p[:, 5] == c).sum() for p in preds))
        if n_gt == 0:
            out[key] = {"gt": 0, "pred": n_pred, "note": "no reference/ground-truth objects of this class"}
            continue
        aps, pr50 = [], (0, 0, n_gt)
        for ti, thr in enumerate(thrs):
            scores, tps = [], []
            for p, g in zip(preds, gts):
                pc, gc = p[p[:, 5] == c], g[g[:, 4] == c]
                if len(pc):
                    sc, tp = _match_image(pc, gc, thr)
                    scores.append(sc); tps.append(tp)
            ap = 0.0
            if scores:
                sc, tp = np.concatenate(scores), np.concatenate(tps)
                o = np.argsort(-sc, kind="stable"); sc, tp = sc[o], tp[o]
                ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
                rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9)
                prec = np.maximum.accumulate(prec[::-1])[::-1]
                idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
                ap = float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))
                if ti == 0:
                    keep = sc >= conf
                    tpk, fpk = int(tp[keep].sum()), int((~tp[keep]).sum())
                    pr50 = (tpk, fpk, n_gt - tpk)
            aps.append(ap)
        tpk, fpk, fnk = pr50
        P = tpk / max(tpk + fpk, 1); R = tpk / max(tpk + fnk, 1)
        out[key] = {"gt": n_gt, "pred_at_conf": tpk + fpk, "precision": round(P, 4), "recall": round(R, 4),
                    "f1": round(2 * P * R / max(P + R, 1e-9), 4), "ap50": round(aps[0], 4), "ap50_95": round(float(np.mean(aps)), 4)}
    valid = [v for v in out.values() if "ap50" in v]
    if valid:
        out["_mean_over_classes_with_gt"] = {k: round(float(np.mean([v[k] for v in valid])), 4)
                                             for k in ("precision", "recall", "f1", "ap50", "ap50_95")}
    return out


def to_orig(det: np.ndarray, r: float, left: int, top: int, off=(0, 0)) -> np.ndarray:
    """Detections in letterbox pixels -> original image pixels (+ optional crop offset)."""
    o = det.copy()
    o[:, [0, 2]] = (det[:, [0, 2]] - left) / r + off[0]
    o[:, [1, 3]] = (det[:, [1, 3]] - top) / r + off[1]
    return o


def draw_compare(img: np.ndarray, cpu: np.ndarray, spyre: np.ndarray, names: list[str] | None, path: Path, title: str = "") -> None:
    """Blue = CPU FP32, red = Spyre FP16 (red drawn thinner, on top). Saved as JPEG at <=1600 px wide."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(img).convert("RGB")
    scale = min(1.0, 1600 / im.width)
    if scale < 1.0:
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    lw = max(2, int(im.width / 500))
    for dets, col, w, dy in ((cpu, (30, 90, 255), lw + 2, -12), (spyre, (255, 40, 40), lw, 2)):
        for r in dets:
            x1, y1, x2, y2 = [float(v) * scale for v in r[:4]]
            d.rectangle([x1, y1, x2, y2], outline=col, width=w)
            lab = (names[int(r[5])] if names and int(r[5]) < len(names) else "") + f" {r[4]:.2f}"
            d.text((x1 + 2, max(y1 + dy, 0)), lab, fill=col)
    d.text((6, 6), f"{title}  blue=CPU FP32 ({len(cpu)})  red=Spyre FP16 ({len(spyre)})", fill=(255, 255, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=88)


def validate_detector(torch, a, files: list[Path], kind: str, ctx: dict | None = None) -> tuple[dict, list]:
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
    drawn = 0
    ncls = len(YOLO_CLASSES) if kind == "yolo11m" else 1
    names_m = YOLO_CLASSES if kind == "yolo11m" else ["face"]
    ev_cpu, ev_sp, ev_ref, ev_gt = [], [], [], []       # per image, original pixels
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
        lr, ll, lt = lb_info(img.shape[0], img.shape[1], size)
        lo_r = postprocess(dec(r_heads), a.conf_eval, a.iou); lo_s = postprocess(dec(s_heads), a.conf_eval, a.iou)
        ev_cpu.append(to_orig(lo_r, lr, ll, lt)); ev_sp.append(to_orig(lo_s, lr, ll, lt))
        ref_o = to_orig(det_r, lr, ll, lt)
        ev_ref.append(np.concatenate([ref_o[:, :4], ref_o[:, 5:6]], 1).astype(np.float32))
        if a.gt:
            ev_gt.append(load_gt(Path(a.gt), f, img.shape[0], img.shape[1]))
        if a.draw and drawn < a.draw_max and (len(det_r) or len(det_s) or k % 10 == 0):
            lr, ll, lt = lb_info(img.shape[0], img.shape[1], size)
            draw_compare(img, to_orig(det_r, lr, ll, lt), to_orig(det_s, lr, ll, lt),
                         YOLO_CLASSES if kind == "yolo11m" else ["face"], Path(a.draw) / kind / f"{f.stem}.jpg", f"{kind} {f.name}")
            drawn += 1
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
        if kind == "yolo11m" and ctx is not None:
            r, left, top = lb_info(img.shape[0], img.shape[1], size)
            for d in det_r:   # vehicle classes only (person excluded)
                if int(d[5]) in (0, 1, 2):
                    ctx.setdefault("vehicles", []).append((img, ((d[0] - left) / r, (d[1] - top) / r, (d[2] - left) / r, (d[3] - top) / r)))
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
    # --- evaluation metrics -------------------------------------------------------------------------------------
    rep["metrics_spyre_vs_cpu_reference"] = {
        "meaning": "CPU FP32 detections at the operating threshold are used as ground truth; low-confidence Spyre detections ranked for AP",
        **det_metrics(ev_sp, ev_ref, ncls, conf, names_m)}
    mm = rep["metrics_spyre_vs_cpu_reference"].get("_mean_over_classes_with_gt")
    if a.gt:
        m_cpu = det_metrics(ev_cpu, ev_gt, ncls, conf, names_m)
        m_sp = det_metrics(ev_sp, ev_gt, ncls, conf, names_m)
        rep["metrics_vs_ground_truth"] = {"labels": a.gt, "cpu_fp32": m_cpu, "spyre_fp16": m_sp}
        a_c, a_s = m_cpu.get("_mean_over_classes_with_gt"), m_sp.get("_mean_over_classes_with_gt")
        if a_c and a_s:
            rep["metrics_vs_ground_truth"]["delta_spyre_minus_cpu"] = {k: round(a_s[k] - a_c[k], 4) for k in a_c}
    gate = a.gate_det if kind == "yolo11m" else a.gate_face
    rep["gates"] = {
        f"class_head_cosine_min>={a.gate_cos}": "PASS" if min(v for i, v in cos_min.items() if is_cls(i)) >= a.gate_cos else "FAIL",
        f"box_iou_mean>={a.gate_iou}": ("n/a (no matched detections)" if not ious else
                                         "PASS" if float(np.mean(ious)) >= a.gate_iou else "FAIL"),
        f"cpu_found_in_spyre>={gate}": ("n/a (no CPU detections: use frames with objects)" if not tot_c else
                                         "PASS" if hit_c / tot_c >= gate else "FAIL"),
    }
    if mm:
        rep["gates"][f"map50_vs_cpu>={a.gate_map}"] = "PASS" if mm["ap50"] >= a.gate_map else "FAIL"
    if a.gt and "delta_spyre_minus_cpu" in rep.get("metrics_vs_ground_truth", {}):
        d = rep["metrics_vs_ground_truth"]["delta_spyre_minus_cpu"]["ap50"]
        rep["gates"][f"gt_map50_drop_spyre_vs_cpu<={a.gate_map_drop}"] = "PASS" if -d <= a.gate_map_drop else "FAIL"
    return rep, faces


def crop_box(img: np.ndarray, box, margin: float = 0.06):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    bx1, by1, bx2, by2 = int(max(x1 - mx, 0)), int(max(y1 - my, 0)), int(min(x2 + mx, w)), int(min(y2 + my, h))
    if bx2 - bx1 < 8 or by2 - by1 < 8:
        return None, None
    return img[by1:by2, bx1:bx2], (bx1, by1)


def sample_evenly(items: list, n: int) -> list:
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def validate_plate(torch, a, ctx: dict) -> dict:
    vehicles = ctx.get("vehicles") or []
    if not vehicles:
        return {"error": "no vehicle boxes from yolo11m (run `yolo11m` on frames with vehicles)"}
    vehicles = sample_evenly(vehicles, a.max_crops)
    slug, mdir = "plate_yolov5n_640", HERE / "models" / "plate_yolov5n_640"
    cfg = load_decode_cfg(mdir)
    size = cfg["imgsz"]
    crops = []
    for img, box in vehicles:
        c, org = crop_box(img, box, 0.04)
        if c is not None:
            crops.append((img, c, org))
    x0 = letterbox(crops[0][1], size)
    print(f"  {len(crops)} vehicle crops; compiling plate detector for Spyre...", flush=True)
    ref, comp = load_pair(torch, slug, a.backend, torch.from_numpy(x0).half().contiguous())
    cos_min: dict = {}
    ious: list[float] = []
    hit_c = tot_c = hit_s = tot_s = 0
    plates = []
    per_img: dict = {}     # id(img) -> [img, cpu boxes, spyre boxes] in original pixels
    t_start = time.time()
    for k, (img, c, org) in enumerate(crops):
        if k % 20 == 0:
            print(f"  crop {k}/{len(crops)}  ({time.time() - t_start:.0f}s)", flush=True)
        x32 = letterbox(c, size)
        with torch.no_grad():
            r_heads = [t.float().numpy() for t in to_list(ref(torch.from_numpy(x32)))]
            s_heads = [t.detach().to("cpu").float().numpy() for t in to_list(comp(torch.from_numpy(x32).half().contiguous()))]
        for i, (r, s) in enumerate(zip(r_heads, s_heads)):
            cos_min[i] = min(cos_min.get(i, 1.0), cosine(r, s))
        det_r = postprocess(yolov5_decode(r_heads, cfg), a.conf_plate, a.iou)
        det_s = postprocess(yolov5_decode(s_heads, cfg), a.conf_plate, a.iou)
        det_r, det_s = det_r[det_r[:, 5] == 0], det_s[det_s[:, 5] == 0]      # class 0 = plate (1/2 = helmet / no_helmet)
        h2, t2 = match_stats(det_r, det_s); h1, t1 = match_stats(det_s, det_r)
        hit_c += h2; tot_c += t2; hit_s += h1; tot_s += t1
        ious += matched_ious(det_r, det_s, True)
        r, left, top = lb_info(c.shape[0], c.shape[1], size)
        if a.draw:
            e = per_img.setdefault(id(img), [img, [], []])
            e[1] += list(to_orig(det_r, r, left, top, org)); e[2] += list(to_orig(det_s, r, left, top, org))
        for d in det_r:
            box = ((d[0] - left) / r + org[0], (d[1] - top) / r + org[1], (d[2] - left) / r + org[0], (d[3] - top) / r + org[1])
            pc, _ = crop_box(img, box, 0.08)
            if pc is not None:
                plates.append(pc)
    ctx["plates"] = plates
    if a.draw:
        for n_, (img, cp, sp) in enumerate(sorted(per_img.values(), key=lambda e: -len(e[1]))[: a.draw_max]):
            draw_compare(img, np.array(cp).reshape(-1, 6), np.array(sp).reshape(-1, 6), ["plate"], Path(a.draw) / "plate" / f"frame_{n_:03d}.jpg", "plate")
    rep = {"model": slug, "vehicle_crops": len(crops), "head_cosine_min": {str(i): round(v, 6) for i, v in cos_min.items()},
           "plates": {"cpu_total": tot_c, "spyre_total": tot_s,
                      "cpu_found_in_spyre": round(hit_c / tot_c, 4) if tot_c else None,
                      "spyre_found_in_cpu": round(hit_s / tot_s, 4) if tot_s else None}}
    if ious:
        iv = np.array(ious)
        rep["box_iou_cpu_vs_spyre"] = {"matched": len(iv), "mean": round(float(iv.mean()), 4), "p5": round(float(np.percentile(iv, 5)), 4),
                                        "min": round(float(iv.min()), 4)}
    rep["gates"] = {
        f"plate_cpu_found_in_spyre>={a.gate_det}": ("n/a (no plates detected: use closer/clearer frames)" if not tot_c else
                                                      "PASS" if hit_c / tot_c >= a.gate_det else "FAIL"),
        f"plate_box_iou_mean>={a.gate_iou}": ("n/a" if not ious else "PASS" if float(np.mean(ious)) >= a.gate_iou else "FAIL")}
    return rep


def ocr_tokens(row: np.ndarray) -> tuple:
    return tuple(int(v) for v in row if int(v) != 32)       # class 32 = padding in the OCR table


def validate_ocr(torch, a, ctx: dict) -> dict:
    from PIL import Image
    from spyre_run_plate import load_kit_model, preprocess
    from plate_decoder_fast import load_fast_decoder
    plates = ctx.get("plates") or []
    if not plates:
        return {"error": "no plate crops (run `yolo11m plate ocr`, on frames where a plate is detected)"}
    plates = sample_evenly(plates, a.max_plates)
    B = a.ocr_batch
    imgs = np.stack([np.asarray(Image.fromarray(p).convert("RGB").resize((80, 64)), dtype=np.uint8) for p in plates])
    x32 = preprocess(torch, imgs)                                  # [N,3,200,200] float32 (same preprocessing as the ONNX graph)
    n = len(imgs)
    pad = (-n) % B
    x32p = torch.cat([x32, x32[-1:].repeat(pad, 1, 1, 1)]) if pad else x32
    print(f"  {n} plate crops; compiling OCR encoder (batch {B}) for Spyre...", flush=True)
    ref_enc, comp = load_pair(torch, "plate_ocr_v5_enc", a.backend, x32p[:B].half().contiguous())
    ref_core = load_kit_model(HERE, "plate_ocr_v5_core").float()
    dec = load_fast_decoder(HERE)
    ref_ids, sp_ids, fcos = [], [], []
    cpu_fast_ids, ref_scores, sp_scores = [], [], []     # control: CPU FP32 encoder + the same fast decoder
    with torch.no_grad():
        for i in range(0, len(x32p), B):
            xb = x32p[i:i + B]
            feat = to_list(comp(xb.half().contiguous()))[0].detach().to("cpu").float()
            fr = to_list(ref_enc(xb))[0].float()
            fcos += [cosine(fr[j].numpy(), feat[j].numpy()) for j in range(B)]
            o = dec(feat)
            sp_ids.append(o[0].numpy()); sp_scores.append(o[1].numpy())
            o2 = dec(fr)
            cpu_fast_ids.append(o2[0].numpy()); ref_scores.append(o2[1].numpy())
            for j in range(B):
                ref_ids.append(ref_core(xb[j:j + 1])[0].reshape(-1).numpy())
    sp_ids = np.concatenate(sp_ids)[:n]; ref_ids = np.stack(ref_ids)[:n]; fcos = fcos[:n]
    cpu_fast_ids = np.concatenate(cpu_fast_ids)[:n]
    ref_scores = np.concatenate(ref_scores)[:n]; sp_scores = np.concatenate(sp_scores)[:n]
    def same(x, y):
        return float(np.mean([ocr_tokens(u) == ocr_tokens(v) for u, v in zip(x, y)]))
    # which side explains the mismatches?  core = original graph (CPU FP32); cpu_fast = CPU FP32 encoder + fast decoder;
    # spyre = Spyre FP16 encoder + fast decoder
    attribution = {"cpu_fast_decoder_vs_core (decoder only)": round(same(ref_ids, cpu_fast_ids), 4),
                   "spyre_vs_cpu_fast_decoder (Spyre encoder only)": round(same(cpu_fast_ids, sp_ids), 4),
                   "spyre_vs_core (total)": round(same(ref_ids, sp_ids), 4)}
    mism = [i for i in range(n) if ocr_tokens(ref_ids[i]) != ocr_tokens(sp_ids[i])]
    # CPU decoding confidence per plate over the REAL character steps only (class 32 = padding steps excluded)
    conf = np.array([float(ref_scores[i][ref_ids[i] != 32].min()) if (ref_ids[i] != 32).any() else 0.0 for i in range(n)])
    attribution["cpu_min_char_prob_quartiles(25/50/75)"] = [round(float(np.percentile(conf, q)), 3) for q in (25, 50, 75)]
    attribution["cpu_min_char_prob_on_mismatches"] = [round(float(conf[i]), 3) for i in mism]
    by_conf = {}
    for thr in (0.5, 0.7, 0.9):
        idx = [i for i in range(n) if conf[i] >= thr]
        by_conf[f"min_char_prob>={thr}"] = {"plates": len(idx),
                                             "exact_match": round(same(ref_ids[idx], sp_ids[idx]), 4) if idx else None}
    attribution["exact_match_by_cpu_confidence"] = by_conf
    if a.save_crops:
        out_dir = Path(a.save_crops); out_dir.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(imgs):
            Image.fromarray(im).resize((320, 256), Image.BICUBIC).save(out_dir / f"plate_{i:03d}{'_MISMATCH' if i in mism else ''}.png")
        attribution["crops_saved_to"] = str(out_dir)
    exact = float(np.mean([ocr_tokens(r) == ocr_tokens(s) for r, s in zip(ref_ids, sp_ids)]))
    pos_acc = float((ref_ids == sp_ids).mean())
    def text(row):
        if a.charset:
            return "".join(a.charset[int(v)] if int(v) < len(a.charset) else "?" for v in row if int(v) != 32)
        return " ".join(str(int(v)) for v in row if int(v) != 32)
    samples = [{"cpu_fp32": text(r), "spyre": text(s), "same": ocr_tokens(r) == ocr_tokens(s)} for r, s in zip(ref_ids[:12], sp_ids[:12])]
    rep = {"model": "plate_ocr_v5 (Spyre encoder + CPU fast decoder) vs CPU FP32 core", "plates": n, "batch": B,
           "encoder_feature_cosine": {"min": round(min(fcos), 6), "mean": round(float(np.mean(fcos)), 6)},
           "attribution": attribution,
           "sequence_exact_match": round(exact, 4), "per_position_accuracy": round(pos_acc, 4),
           "mismatches": [{"plate_index": i, "cpu_fp32": text(ref_ids[i]), "spyre": text(sp_ids[i])} for i in mism][:10],
           "samples": samples,
           "note": "plate crops come from the CPU detector on real frames; no ground-truth text, so this measures Spyre vs CPU, not absolute OCR accuracy"
                   + ("" if a.charset else "; no --charset given, tokens are class ids")}
    rep["gates"] = {f"ocr_sequence_exact>={a.gate_face}": "PASS" if exact >= a.gate_face else "FAIL",
                    f"encoder_feature_cos_min>={a.gate_cos}": "PASS" if min(fcos) >= a.gate_cos else "FAIL"}
    return rep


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
    ap.add_argument("--models", nargs="+", choices=["yolo11m", "scrfd", "aroface", "plate", "ocr"], default=["yolo11m", "scrfd", "aroface"])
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
    ap.add_argument("--conf-plate", type=float, default=0.25)
    ap.add_argument("--max-crops", type=int, default=60, help="vehicle crops fed to the plate detector")
    ap.add_argument("--max-plates", type=int, default=64, help="plate crops fed to OCR")
    ap.add_argument("--ocr-batch", type=int, default=8)
    ap.add_argument("--draw", default=None, help="directory: save frames with CPU (blue) vs Spyre (red) boxes, under <dir>/<model>/")
    ap.add_argument("--draw-max", type=int, default=40, help="max annotated images per model")
    ap.add_argument("--save-crops", default=None, help="directory: write the OCR input crops (mismatches are tagged) for visual inspection")
    ap.add_argument("--charset", default=None, help="string where character i is class id i of the OCR (optional; else ids are printed)")
    ap.add_argument("--gt", default=None, help="directory of YOLO-format label txt (one per image stem, normalised class cx cy w h; "
                    "class ids = model class ids; scrfd: 0=face) -> absolute precision/recall/mAP for CPU and Spyre")
    ap.add_argument("--conf-eval", type=float, default=0.05, help="low score threshold used to rank detections for AP")
    ap.add_argument("--gate-map", type=float, default=0.98, help="Spyre mAP@0.5 against the CPU reference (proposed)")
    ap.add_argument("--gate-map-drop", type=float, default=0.01, help="max mAP@0.5 drop Spyre vs CPU against real labels (proposed)")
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
    order = [m for m in ("yolo11m", "scrfd", "aroface", "plate", "ocr") if m in a.models]
    # dependencies: aroface needs SCRFD faces; plate needs yolo11m vehicles; ocr needs plate crops (earlier stages are run and reported too)
    for need, after in (("scrfd", "aroface"), ("yolo11m", "plate"), ("plate", "ocr")):
        if after in order and need not in order:
            order.insert(order.index(after), need)
    if "ocr" in order and "yolo11m" not in order:
        order.insert(0, "yolo11m")
    ctx: dict = {}
    for m in order:
        print(f"== {m}", flush=True)
        t0 = time.time()
        if m == "aroface":
            rep = validate_aroface(torch, a, faces)
        elif m == "plate":
            rep = validate_plate(torch, a, ctx)
        elif m == "ocr":
            rep = validate_ocr(torch, a, ctx)
        else:
            rep, fc = validate_detector(torch, a, files, m, ctx)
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
