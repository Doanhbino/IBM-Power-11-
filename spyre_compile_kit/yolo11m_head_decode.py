#!/usr/bin/env python3
"""CPU decode for the yolo11m Spyre cut model (`yolo11m_traffic_spyre_cut`).

The Spyre graph ends at the six Detect-head convolutions. DFL, anchor decode and the
final concat run here on the CPU (numpy), reproducing the original ONNX `output0` [1, 4+nc, 8400].

Input order (as returned by the cut model):
    box0 [1,64,80,80], cls0 [1,nc,80,80], box1 [1,64,40,40], cls1 [1,nc,40,40], box2 [1,64,20,20], cls2 [1,nc,20,20]
Run `--verify` (needs onnx + onnxruntime) to compare against the original ONNX.
"""
from __future__ import annotations

import argparse
import numpy as np

STRIDES = (8, 16, 32)
REG_MAX = 16


def _softmax(x: np.ndarray, axis: int) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def decode_heads(heads, strides=STRIDES, reg_max: int = REG_MAX) -> np.ndarray:
    """heads: [box0, cls0, box1, cls1, box2, cls2] -> [1, 4+nc, A] (cx, cy, w, h, class scores)."""
    boxes, scores = [], []
    for lvl, stride in enumerate(strides):
        box = np.asarray(heads[2 * lvl], dtype=np.float32)
        cls = np.asarray(heads[2 * lvl + 1], dtype=np.float32)
        n, _, h, w = box.shape
        dist = box.reshape(n, 4, reg_max, h * w)
        prob = _softmax(dist, axis=2)
        ltrb = (prob * np.arange(reg_max, dtype=np.float32).reshape(1, 1, reg_max, 1)).sum(axis=2)  # [n,4,hw]
        gy, gx = np.meshgrid(np.arange(h, dtype=np.float32) + 0.5, np.arange(w, dtype=np.float32) + 0.5, indexing="ij")
        anchor = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=0)[None]  # [1,2,hw]
        x1y1 = anchor - ltrb[:, :2]
        x2y2 = anchor + ltrb[:, 2:]
        cxcy = (x1y1 + x2y2) / 2.0
        wh = x2y2 - x1y1
        boxes.append(np.concatenate([cxcy, wh], axis=1) * stride)
        scores.append(1.0 / (1.0 + np.exp(-cls.reshape(n, cls.shape[1], h * w))))
    return np.concatenate([np.concatenate(boxes, axis=2), np.concatenate(scores, axis=2)], axis=1)


def _verify(onnx_path: str, seed: int) -> int:
    import onnx
    import onnxruntime as ort

    model = onnx.load(onnx_path)
    names = []
    for i in range(3):
        names += [f"/model.23/cv2.{i}/cv2.{i}.2/Conv_output_0", f"/model.23/cv3.{i}/cv3.{i}.2/Conv_output_0"]
    existing = {o for node in model.graph.node for o in node.output}
    missing = [n for n in names if n not in existing]
    if missing:
        raise SystemExit(f"head tensors not found in ONNX: {missing}")
    for n in names:
        model.graph.output.append(onnx.helper.make_empty_tensor_value_info(n))
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    x = np.random.default_rng(seed).random(inp.shape, dtype=np.float32)
    outs = sess.run(None, {inp.name: x})
    ref, heads = outs[0], outs[1:]
    got = decode_heads(heads)
    diff = np.abs(ref - got)
    print(f"ref {ref.shape} got {got.shape} max|diff|={diff.max():.3e} mean={diff.mean():.3e}")
    return 0 if ref.shape == got.shape and diff.max() < 1e-3 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", metavar="ONNX", help="compare decode_heads() with the original ONNX output0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.verify:
        raise SystemExit(_verify(a.verify, a.seed))
    ap.print_help()
