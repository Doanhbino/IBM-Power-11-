#!/usr/bin/env python3
"""Agreement of RT-DETR detections between the 4MP main stream and lower-resolution / lower-bitrate versions of the SAME video.
There is no ground truth: the 4MP detections are the reference, so this measures how much is lost by running on the sub-stream
(recall = reference detections found again, precision = new detections that also exist in the reference), NOT absolute accuracy.
Needs torch, onnx, onnxruntime, PIL, ffmpeg (dev venv, not the Spyre container). Encoder = CPU FP32 reference, decoder = decoder_cut_q300_r.onnx.

  python eval_rtdetr_res.py --video cam.mp4 --work DIR [--every 2.0] [--conf 0.4] \
      [--variant 720p_crf28:1280:720:-crf 28] [--variant 720p_1M:1280:720:-b:v 1M]   (name:W:H:ffmpeg encode args)"""
from __future__ import annotations
import argparse, json, subprocess, sys, shutil
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SLUG = "rtdetrv2_r18_enc3"
NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
SIZES = [("<24px", 0, 24), ("24-48px", 24, 48), (">=48px", 48, 1e9)]       # box height in the 640x640 network input


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{' '.join(cmd[:3])}... failed:\n{r.stderr[-800:]}")


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    i = iw * ih
    return i / max(a[2] * a[3] + b[2] * b[3] - i, 1e-9)


def match(ref, got):
    """greedy by confidence, same class, IoU>=0.5. ref/got: [(cls, score, cxcywh)] -> list of matched pairs (ref_i, got_j)"""
    used, pairs = set(), []
    for i, (c, s, b) in sorted(enumerate(ref), key=lambda t: -t[1][1]):
        best, bj = 0.5, -1
        for j, (c2, s2, b2) in enumerate(got):
            if j in used or c2 != c: continue
            v = iou(b, b2)
            if v >= best: best, bj = v, j
        if bj >= 0: used.add(bj); pairs.append((i, bj))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--every", type=float, default=2.0, help="one frame every N seconds"); ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--variant", action="append", default=[], help="name:W:H:ffmpeg-encode-args (codec libx265 added)")
    ap.add_argument("--ffmpeg", default="ffmpeg"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    variants = [("4mp", None)]
    for v in (a.variant or ["720p_crf28:1280:720:-crf 28", "720p_1M:1280:720:-b:v 1M"]):
        name, w, h, enc = v.split(":", 3); variants.append((name, (int(w), int(h), enc.split())))
    fps = f"fps=1/{a.every}"
    for name, spec in variants:                                    # PNG frames at the same timestamps for every variant
        d = work / name
        if d.exists() and any(d.glob("*.png")): continue
        d.mkdir(exist_ok=True)
        if spec is None:
            run([a.ffmpeg, "-y", "-i", a.video, "-vf", fps, str(d / "%04d.png")])
        else:
            w, h, enc = spec; clip = work / f"{name}.mp4"
            run([a.ffmpeg, "-y", "-i", a.video, "-an", "-vf", f"scale={w}:{h}:flags=bicubic", "-c:v", "libx265", "-preset", "veryfast",
                 "-x265-params", "keyint=50:min-keyint=50:scenecut=0", "-r", "25", *enc, str(clip)])
            print(f"{name}: encoded {clip.stat().st_size/1e6:.1f} MB")
            run([a.ffmpeg, "-y", "-i", str(clip), "-vf", fps, str(d / "%04d.png")])
    import onnxruntime as ort, torch
    from PIL import Image
    sys.path.insert(0, str(HERE))
    import onnx_torch
    from spyre_run_rtdetr import FEATS, dets
    mdir = HERE / "models" / SLUG
    torch.set_num_threads(8)
    enc = onnx_torch.load_graph(mdir, "cpu", mdir / "weights_fp16.pt").float().eval()
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    dec = ort.InferenceSession(str(mdir / "decoder_cut_q300_r.onnx"), so, providers=["CPUExecutionProvider"])
    files = sorted((work / "4mp").glob("*.png"))
    if a.limit: files = files[:a.limit]
    D = {}
    for name, _ in variants:
        out = []
        for f in files:
            im = Image.open(work / name / f.name).convert("RGB").resize((640, 640), Image.BILINEAR)
            x = torch.from_numpy(np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0)
            with torch.no_grad():
                feats = [t.numpy() for t in enc(x)]
            lg, bx = dec.run(None, dict(zip(FEATS, feats)))
            out.append([(c, s, [v * 640 for v in b]) for c, s, b in dets(lg, bx, a.conf)])
        D[name] = out
        print(f"{name}: {len(files)} frames, {sum(len(o) for o in out)} detections")
    ref = D["4mp"]; res = {"frames": len(files), "conf": a.conf, "variants": {}}
    for name, _ in variants[1:]:
        tot = {"ref": 0, "got": 0, "tp": 0}; cls, sz = {}, {}
        dconf, diou = [], []; conf_hit = {t: [0, 0] for t in (0.4, 0.6, 0.8, 0.9)}
        for r, g in zip(ref, D[name]):
            pairs = match(r, g)
            tot["ref"] += len(r); tot["got"] += len(g); tot["tp"] += len(pairs)
            for i, j in pairs:
                dconf.append(g[j][1] - r[i][1]); diou.append(iou(r[i][2], g[j][2]))
            hit = {i for i, _ in pairs}
            for i, (c, s, b) in enumerate(r):
                for t in conf_hit:
                    if s >= t: conf_hit[t][0] += 1; conf_hit[t][1] += i in hit
                k = NAMES.get(c, "other"); e = cls.setdefault(k, [0, 0]); e[0] += 1; e[1] += i in hit
                for sn, lo, hi in SIZES:
                    if lo <= b[3] < hi: e2 = sz.setdefault(sn, [0, 0]); e2[0] += 1; e2[1] += i in hit
        res["variants"][name] = {**tot, "recall": tot["tp"] / max(tot["ref"], 1), "precision": tot["tp"] / max(tot["got"], 1),
                                 "mean_dconf": float(np.mean(dconf)), "mean_iou": float(np.mean(diou)),
                                 "recall_by_class": {k: (v[1] / v[0], v[0]) for k, v in cls.items()},
                                 "recall_by_size": {k: (v[1] / v[0], v[0]) for k, v in sz.items()},
                                 "recall_by_ref_score": {str(t): (conf_hit[t][1] / max(conf_hit[t][0], 1), conf_hit[t][0]) for t in conf_hit}}
        r_ = res["variants"][name]
        print(f"\n== {name} vs 4MP reference (conf>={a.conf}, IoU>=0.5, same class)\n  recall {100*r_['recall']:.1f}% ({tot['tp']}/{tot['ref']})  precision {100*r_['precision']:.1f}% ({tot['tp']}/{tot['got']})"
              f"  mean score change {r_['mean_dconf']:+.3f}  mean IoU of matches {r_['mean_iou']:.3f}")
        print("  recall by class: " + ", ".join(f"{k} {100*v[1]/v[0]:.0f}% (n={v[0]})" for k, v in sorted(cls.items(), key=lambda t: -t[1][0])))
        print("  recall by reference score: " + ", ".join(f"score>={t} {100*v[1]/max(v[0],1):.0f}% (n={v[0]})" for t, v in conf_hit.items()))
        print("  recall by size : " + ", ".join(f"{k} {100*sz[k][1]/sz[k][0]:.0f}% (n={sz[k][0]})" for k in [s[0] for s in SIZES] if k in sz))
    (work / "result.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
