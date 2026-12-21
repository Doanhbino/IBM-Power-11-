#!/usr/bin/env python3
"""Make a copy of decoder_cut.onnx with fewer queries (TopK K: 300 -> N) and compare detections vs the 300-query decoder
on real frames (CPU FP32 encoder as feature source). Needs onnx, onnxruntime, torch (e.g. dev venv), not the Spyre container.

  python make_decoder_topk.py --queries 100 --frames DIR [--limit 40] [--threads 1] [--conf 0.25]
Writes models/rtdetrv2_r18_enc3/decoder_cut_q<N>.onnx and prints: ms/frame (both), detections kept, box IoU, class agreement."""
from __future__ import annotations

import argparse, statistics, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SLUG = "rtdetrv2_r18_enc3"


def reorder_bbox_head(m, n: int) -> None:
    """Run enc_bbox_head (3 per-token Linear layers) AFTER TopK on the n selected tokens instead of on all 8400.
    Exact: the head is token-wise, and GatherElements(head(x)+anchors) == head(gather(x)) + gather(anchors)."""
    import onnx
    from onnx import numpy_helper as nh, helper
    g = m.graph
    init = {i.name: i for i in g.initializer}
    def setshape(name, vals):
        assert name in init, name
        init[name].CopyFrom(nh.from_array(np.array(vals, dtype=np.int64), name=name))
    for k in (36, 42, 48): setshape(f"gemm_input_shape_token_{k}", [n, 256])
    for k in (39, 45): setshape(f"gemm_output_shape_token_{k}", [1, n, 256])
    setshape("gemm_output_shape_token_51", [1, n, 4])
    byname = {x.name: x for x in g.node}
    head_in = byname["gemm_input_reshape_token_38"]                 # first reshape of enc_bbox_head: now reads the gathered tokens
    assert head_in.input[0] == "/model/decoder/enc_output/norm/Add_1_output_0"
    head_in.input[0] = "/model/decoder/GatherElements_1_output_0"
    add = byname["/model/decoder/Add"]
    anchors = [x for x in add.input if x == "model.decoder.anchors"]
    assert len(anchors) == 1
    tile = byname["/model/decoder/Tile"].output[0]
    g.node.append(helper.make_node("GatherElements", ["model.decoder.anchors", tile], ["anchors_topk"], name="anchors_topk_gather", axis=1))
    add.input[:] = ["anchors_topk" if x == "model.decoder.anchors" else x for x in add.input]
    old = byname["/model/decoder/GatherElements"]                    # gathers the head output after Add: no longer needed
    for x in g.node:
        x.input[:] = [add.output[0] if v == old.output[0] else v for v in x.input]
    g.node.remove(old)
    # restore topological order
    have = {i.name for i in g.initializer} | {i.name for i in g.input}
    pending, ordered = list(g.node), []
    while pending:
        nxt = [x for x in pending if all((v == "" or v in have) for v in x.input)]
        assert nxt, "cycle / missing input"
        for x in nxt: have.update(x.output)
        ordered += nxt; pending = [x for x in pending if x not in nxt]
    del g.node[:]; g.node.extend(ordered)


def patch(src: Path, dst: Path, n: int, reorder: bool = False) -> None:
    import onnx
    from onnx import numpy_helper as nh
    m = onnx.load(str(src))
    g = m.graph
    if n == 300:                                       # nothing to change for the query count
        if reorder:
            reorder_bbox_head(m, n)
            del g.value_info[:]
            onnx.save(onnx.shape_inference.infer_shapes(m), str(dst))
        else:
            onnx.save(m, str(dst))
        return
    topk = [x for x in g.node if x.op_type == "TopK"]
    assert len(topk) == 1, f"expected 1 TopK, found {len(topk)}"
    kname = topk[0].input[1]
    done = False
    for x in g.node:
        if x.op_type == "Constant" and kname in x.output:
            old = nh.to_array(x.attribute[0].t)
            assert int(old.flat[0]) == 300, f"K constant is {old}"
            x.attribute[0].t.CopyFrom(nh.from_array(np.array(n, dtype=old.dtype).reshape(old.shape)))
            done = True
    if not done:                                     # K stored as an initializer instead
        for i in g.initializer:
            if i.name == kname:
                old = nh.to_array(i); assert int(old.flat[0]) == 300
                i.CopyFrom(nh.from_array(np.array(n, dtype=old.dtype).reshape(old.shape), name=kname)); done = True
    assert done, "TopK K constant not found"
    # the exported graph also has static Reshape/shape vectors with the literal 300 (queries); no other shape value is a multiple of 300
    changed = 0
    for i in g.initializer:
        if i.data_type == onnx.TensorProto.INT64 and len(i.dims) == 1 and i.dims[0] <= 6 and i.name != kname:
            arr = nh.to_array(i)
            if (arr == 300).any():
                i.CopyFrom(nh.from_array(np.where(arr == 300, n, arr).astype(np.int64), name=i.name)); changed += 1
    for x in g.node:
        if x.op_type == "Constant" and x.attribute[0].t.data_type == onnx.TensorProto.INT64:
            arr = nh.to_array(x.attribute[0].t)
            if arr.size <= 6 and (arr == 300).any() and kname not in x.output:
                x.attribute[0].t.CopyFrom(nh.from_array(np.where(arr == 300, n, arr).astype(np.int64))); changed += 1
    print(f"patched K and {changed} shape vectors (300 -> {n})")
    for o in g.output:                               # static output dims 300 -> n
        o.type.tensor_type.shape.dim[1].dim_value = n
    del g.value_info[:]                              # stale shapes
    if reorder:
        reorder_bbox_head(m, n)
    del g.value_info[:]
    m = onnx.shape_inference.infer_shapes(m)
    onnx.save(m, str(dst))


def iou(a, b):  # cxcywh normalised
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    i = iw * ih
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--reorder", action="store_true", help="run enc_bbox_head after TopK (exact, saves the head on 8400 tokens)")
    ap.add_argument("--frames"); ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--threads", type=int, default=1); ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    mdir = HERE / "models" / SLUG
    dst = mdir / f"decoder_cut_q{a.queries}{'_r' if a.reorder else ''}.onnx"
    patch(mdir / "decoder_cut.onnx", dst, a.queries, a.reorder)
    print("wrote", dst)
    if not a.frames:
        return
    import onnxruntime as ort, torch
    from PIL import Image
    sys.path.insert(0, str(HERE))
    import onnx_torch
    from spyre_run_rtdetr import FEATS, dets
    torch.set_num_threads(4)
    enc = onnx_torch.load_graph(mdir, "cpu", mdir / "weights_fp16.pt").float().eval()
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    s300 = ort.InferenceSession(str(mdir / "decoder_cut.onnx"), so, providers=["CPUExecutionProvider"])
    sN = ort.InferenceSession(str(dst), so, providers=["CPUExecutionProvider"])
    files = sorted(Path(a.frames).glob("*.jpg"))[:: max(1, len(list(Path(a.frames).glob('*.jpg'))) // a.limit)][: a.limit]
    t300, tN, n300, nN, matched, clsok, ious, maxd = [], [], 0, 0, 0, 0, [], 0.0
    for k, f in enumerate(files):
        im = Image.open(f).convert("RGB").resize((640, 640), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0)
        with torch.no_grad():
            feats = [t.numpy() for t in enc(x)]
        feed = dict(zip(FEATS, feats))
        for _ in range(1 if k else 3):
            s300.run(None, feed); sN.run(None, feed)
        t0 = time.perf_counter(); l3, b3 = s300.run(None, feed); t300.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter(); lN, bN = sN.run(None, feed); tN.append((time.perf_counter() - t0) * 1000)
        if l3.shape == lN.shape:
            maxd = max(maxd, float(np.abs(l3 - lN).max()), float(np.abs(b3 - bN).max()))
        d3, dN = dets(l3, b3, a.conf), dets(lN, bN, a.conf)
        n300 += len(d3); nN += len(dN)
        used = set()
        for c, s, b in d3:                         # every 300-query detection: is there a matching one with 100 queries?
            best, bj = 0, -1
            for j, (c2, s2, b2) in enumerate(dN):
                if j in used: continue
                v = iou(b, b2)
                if v > best: best, bj = v, j
            if bj >= 0 and best >= 0.5:
                used.add(bj); matched += 1; ious.append(best); clsok += int(dN[bj][0] == c)
    print(f"frames {len(files)}  threads {a.threads}  conf {a.conf}")
    print(f"decoder ms/frame p50: 300 queries {statistics.median(t300):.1f}   {a.queries} queries {statistics.median(tN):.1f}   (x{statistics.median(t300)/statistics.median(tN):.2f})")
    if a.queries == 300: print(f"max |diff| of raw outputs vs original decoder: {maxd:.3e}")
    print(f"detections: 300q {n300}, {a.queries}q {nN}; 300q detections matched (IoU>=0.5): {matched}/{n300} = {100*matched/max(1,n300):.1f}%, same class {clsok}/{matched}, mean IoU {np.mean(ious) if ious else 0:.4f}")


if __name__ == "__main__":
    main()
