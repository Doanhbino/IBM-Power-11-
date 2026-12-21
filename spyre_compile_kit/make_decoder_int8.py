#!/usr/bin/env python3
"""INT8 (dynamic, weights int8 + activations quantised at run time) copy of the RT-DETR CPU decoder, and a comparison with FP32.

Gemm nodes (all have constant weights) are rewritten to MatMul + Add, then onnxruntime quantize_dynamic turns the MatMuls into
MatMulInteger. Base model = decoder_cut_q300_r.onnx (make_decoder_topk.py --queries 300 --reorder; exact vs the original).
Needs onnx, onnxruntime, torch, PIL (dev venv). Speed on this machine is only indicative: measure on Power11 (MLAS int8 kernels differ).

  python make_decoder_int8.py --frames DIR [--limit 30] [--exclude-regex REGEX] [--per-channel] [--weight-type qint8|quint8] [--tag NAME]
Writes models/rtdetrv2_r18_enc3/decoder_cut_<tag>.onnx"""
from __future__ import annotations

import argparse, re, statistics, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SLUG = "rtdetrv2_r18_enc3"


def gemm_to_matmul(src: Path, dst: Path) -> int:
    import onnx
    from onnx import numpy_helper as nh, helper
    m = onnx.load(str(src)); g = m.graph
    init = {i.name: i for i in g.initializer}
    new_nodes, n = [], 0
    for x in g.node:
        if x.op_type != "Gemm":
            new_nodes.append(x); continue
        at = {a.name: (a.f if a.type == 1 else a.i) for a in x.attribute}
        assert at.get("alpha", 1.0) == 1.0 and at.get("beta", 1.0) == 1.0 and not at.get("transA", 0)
        a_in, w, b = x.input[0], x.input[1], x.input[2]
        if at.get("transB", 0):
            wt = nh.to_array(init[w]).T.copy(); w2 = w + "_T"
            g.initializer.append(nh.from_array(wt, name=w2)); w = w2
        mm = x.name + "_mm"
        new_nodes.append(helper.make_node("MatMul", [a_in, w], [mm], name=x.name + "/MatMul_q"))
        new_nodes.append(helper.make_node("Add", [mm, b], [x.output[0]], name=x.name + "/Add_q"))
        n += 1
    del g.node[:]; g.node.extend(new_nodes)
    onnx.save(m, str(dst))
    return n


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    i = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True); ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--threads", type=int, default=1); ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--exclude-regex", default=None, help="Gemm node names matching this regex stay FP32")
    ap.add_argument("--per-channel", action="store_true"); ap.add_argument("--weight-type", default="qint8", choices=["qint8", "quint8"])
    ap.add_argument("--tag", default="int8")
    a = ap.parse_args()
    import onnx, onnxruntime as ort, torch
    from onnxruntime.quantization import quantize_dynamic, QuantType
    from PIL import Image
    sys.path.insert(0, str(HERE))
    import onnx_torch
    from spyre_run_rtdetr import FEATS, dets
    mdir = HERE / "models" / SLUG
    base = mdir / "decoder_cut_q300_r.onnx"
    if not base.is_file():
        raise SystemExit(f"{base} missing: python make_decoder_topk.py --queries 300 --reorder")
    mm = mdir / "_decoder_matmul.onnx"
    print("Gemm -> MatMul+Add:", gemm_to_matmul(base, mm))
    excl = []
    if a.exclude_regex:
        rx = re.compile(a.exclude_regex)
        excl = [n.name for n in onnx.load(str(mm)).graph.node if n.op_type == "MatMul" and rx.search(n.name)]
    dst = mdir / f"decoder_cut_{a.tag}.onnx"
    quantize_dynamic(str(mm), str(dst), weight_type=QuantType.QInt8 if a.weight_type == "qint8" else QuantType.QUInt8,
                     per_channel=a.per_channel, nodes_to_exclude=excl, op_types_to_quantize=["MatMul"])
    mm.unlink()
    ops = {}
    for n in onnx.load(str(dst)).graph.node: ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print("wrote", dst, "| MatMulInteger", ops.get("MatMulInteger", 0), "| excluded", len(excl), "| size MB", round(dst.stat().st_size / 1e6, 1))

    torch.set_num_threads(4)
    enc = onnx_torch.load_graph(mdir, "cpu", mdir / "weights_fp16.pt").float().eval()
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    sF = ort.InferenceSession(str(base), so, providers=["CPUExecutionProvider"])
    sQ = ort.InferenceSession(str(dst), so, providers=["CPUExecutionProvider"])
    allf = sorted(Path(a.frames).glob("*.jpg"))
    files = allf[:: max(1, len(allf) // a.limit)][: a.limit]
    tF, tQ, nF, nQ, matched, clsok, ious, sdiff = [], [], 0, 0, 0, 0, [], []
    for k, f in enumerate(files):
        im = Image.open(f).convert("RGB").resize((640, 640), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0)
        with torch.no_grad():
            feed = dict(zip(FEATS, [t.numpy() for t in enc(x)]))
        for _ in range(1 if k else 3):
            sF.run(None, feed); sQ.run(None, feed)
        t0 = time.perf_counter(); lF, bF = sF.run(None, feed); tF.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter(); lQ, bQ = sQ.run(None, feed); tQ.append((time.perf_counter() - t0) * 1000)
        dF, dQ = dets(lF, bF, a.conf), dets(lQ, bQ, a.conf)
        nF += len(dF); nQ += len(dQ); used = set()
        sdiff.append(float(np.abs(1 / (1 + np.exp(-lF)) - 1 / (1 + np.exp(-lQ))).max()))
        for c, s, b in dF:
            best, bj = 0, -1
            for j, (c2, s2, b2) in enumerate(dQ):
                if j in used: continue
                v = iou(b, b2)
                if v > best: best, bj = v, j
            if bj >= 0 and best >= 0.5:
                used.add(bj); matched += 1; ious.append(best); clsok += int(dQ[bj][0] == c)
    print(f"frames {len(files)} threads {a.threads} conf {a.conf}")
    print(f"decoder ms p50: fp32 {statistics.median(tF):.1f}  int8 {statistics.median(tQ):.1f}  (x{statistics.median(tF)/statistics.median(tQ):.2f})  [x86 dev: indicative only]")
    print(f"detections fp32 {nF}, int8 {nQ}; fp32 detections matched IoU>=0.5: {matched}/{nF} = {100*matched/max(1,nF):.1f}%, same class {clsok}/{matched}, mean IoU {np.mean(ious) if ious else 0:.4f}; max prob diff {max(sdiff):.3f}")


if __name__ == "__main__":
    main()
