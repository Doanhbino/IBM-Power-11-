#!/usr/bin/env python3
"""CPU decode for `faces_yolov5_spyre_cut` (YOLOv5-face head, 3 anchors x 16 values per cell).

Spyre graph returns the three Detect convolutions [B,48,80,80], [B,48,40,40], [B,48,20,20].
Per anchor the 16 channels are: x y w h obj | 5 landmark (x,y) pairs | cls.
Output of decode_heads: [B, N, 16] identical in layout to the original ONNX `output`
(x y w h in pixels of the 640x640 input, obj/cls as probabilities, landmarks in pixels).
Run `--verify <faces.onnx>` (needs onnx + onnxruntime) to compare against the original ONNX.
"""
from __future__ import annotations

import argparse
import numpy as np

STRIDES = (8, 16, 32)
ANCHORS = (
    ((4, 5), (8, 10), (13, 16)),
    ((23, 29), (43, 55), (73, 105)),
    ((146, 217), (231, 300), (335, 433)),
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def decode_heads(heads, strides=STRIDES, anchors=ANCHORS) -> np.ndarray:
    outs = []
    for head, stride, anc in zip(heads, strides, anchors):
        p = np.asarray(head, dtype=np.float32)
        b, c, h, w = p.shape
        na = len(anc)
        p = p.reshape(b, na, c // na, h, w).transpose(0, 1, 3, 4, 2)          # [b, na, h, w, 16]
        gy, gx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        grid = np.stack([gx, gy], axis=-1)[None, None]                         # [1,1,h,w,2]
        ag = np.asarray(anc, dtype=np.float32).reshape(1, na, 1, 1, 2)
        xy = (_sigmoid(p[..., 0:2]) * 2.0 - 0.5 + grid) * stride
        wh = (_sigmoid(p[..., 2:4]) * 2.0) ** 2 * ag
        obj = _sigmoid(p[..., 4:5])
        lm = p[..., 5:15].reshape(b, na, h, w, 5, 2) * ag[..., None, :] + grid[..., None, :] * stride
        cls = _sigmoid(p[..., 15:16])
        out = np.concatenate([xy, wh, obj, lm.reshape(b, na, h, w, 10), cls], axis=-1)
        outs.append(out.reshape(b, -1, 16))
    return np.concatenate(outs, axis=1)


def _verify(onnx_path: str, seed: int) -> int:
    import onnx
    import onnxruntime as ort

    model = onnx.load(onnx_path)
    names = [f"/model.23/m.{i}/Conv_output_0" for i in range(3)]
    existing = {o for node in model.graph.node for o in node.output}
    if any(n not in existing for n in names):
        raise SystemExit("head tensors not found in ONNX")
    for n in names:
        model.graph.output.append(onnx.helper.make_empty_tensor_value_info(n))
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [1 if isinstance(d, str) else d for d in inp.shape]
    x = np.random.default_rng(seed).random(shape, dtype=np.float32)
    if "float16" in inp.type:
        x = x.astype(np.float16)
    outs = [np.asarray(o, dtype=np.float32) for o in sess.run(None, {inp.name: x})]
    ref, heads = outs[0], outs[1:]
    got = decode_heads(heads)
    print(f"ref {ref.shape} got {got.shape}")
    if ref.shape != got.shape:
        return 1
    d = np.abs(ref - got)
    print(f"max|diff|={d.max():.3e} mean={d.mean():.3e}; per-column max:", np.round(d.max(axis=(0, 1)), 5).tolist())
    # The ONNX computes in FP16 (spacing 0.25-0.5 near 500-640 px), so compare relative to magnitude.
    rel = d / (np.abs(ref) + 1.0)
    print(f"max relative diff (|d|/(|ref|+1)) = {rel.max():.3e}")
    return 0 if rel.max() < 2e-3 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", metavar="ONNX")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.verify:
        raise SystemExit(_verify(a.verify, a.seed))
    ap.print_help()
