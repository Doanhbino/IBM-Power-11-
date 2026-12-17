#!/usr/bin/env python3
"""CPU decode for the SCRFD-10G Spyre cut (`scrfd_10g_spyre_cut*`), 2 anchors per cell, strides 8/16/32.

Spyre graph returns nine convolutions in this order (per stride): cls [B,2,H,W], reg [B,8,H,W], kps [B,20,H,W].
decode_heads -> scores [B,N,1] (sigmoid), boxes xyxy [B,N,4] (input pixels), kps [B,N,10] (input pixels),
matching the pre-NMS tensors of the original ONNX (`post_*`). NMS is done by the caller.
Run `--verify <scrfd onnx> --size 640` (needs onnx + onnxruntime) to compare with the original ONNX.
"""
from __future__ import annotations

import argparse
import numpy as np

STRIDES = (8, 16, 32)
NUM_ANCHORS = 2


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def decode_level(cls, reg, kps, stride: int):
    cls, reg, kps = (np.asarray(t, dtype=np.float32) for t in (cls, reg, kps))
    b, _, h, w = cls.shape
    n = h * w * NUM_ANCHORS
    score = _sigmoid(cls.transpose(0, 2, 3, 1).reshape(b, n, 1))
    dist = reg.transpose(0, 2, 3, 1).reshape(b, n, 4) * stride
    kp = kps.transpose(0, 2, 3, 1).reshape(b, n, 5, 2) * stride
    gy, gx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    centre = np.repeat(np.stack([gx, gy], axis=-1).reshape(-1, 2) * stride, NUM_ANCHORS, axis=0)[None]  # [1,n,2]
    boxes = np.concatenate([centre - dist[..., :2], centre + dist[..., 2:]], axis=-1)
    return score, boxes, (kp + centre[:, :, None, :]).reshape(b, n, 10)


def decode_heads(heads, strides=STRIDES):
    parts = [decode_level(heads[3 * i], heads[3 * i + 1], heads[3 * i + 2], s) for i, s in enumerate(strides)]
    return tuple(np.concatenate([p[k] for p in parts], axis=1) for k in range(3))


def to_cxcywh_score(scores, boxes) -> np.ndarray:
    """-> [1, 5, N] (cx, cy, w, h, score) so a single-class NMS can be reused."""
    b = boxes[0]
    cxcy = (b[:, :2] + b[:, 2:]) / 2
    wh = b[:, 2:] - b[:, :2]
    return np.concatenate([cxcy, wh, scores[0]], axis=1).T[None]


def _verify(onnx_path: str, size: int, seed: int) -> int:
    import onnx
    import onnxruntime as ort

    model = onnx.load(onnx_path)
    producer = {o: n for n in model.graph.node for o in n.output}
    head_names = ["441", "443", "444", "464", "466", "467", "487", "489", "490"]
    sig = [n.output[0] for n in model.graph.node if n.op_type == "Sigmoid" and n.output[0].startswith("post_")]
    boxes = [n.output[0] for n in model.graph.node if n.op_type == "Concat" and len(n.input) == 2
             and all(producer.get(i) is not None and producer[i].op_type in ("Sub", "Add") for i in n.input)]
    kps = [n.output[0] for n in model.graph.node if n.op_type == "Reshape" and n.output[0].startswith("post_")
           and len(n.input) == 2 and "const" in n.input[1]
           and producer.get(n.input[0]) is not None and producer[n.input[0]].op_type == "Add"]
    print("tensors:", sig, boxes, kps)
    extra = head_names + sig + boxes + kps
    for n in extra:
        model.graph.output.append(onnx.helper.make_empty_tensor_value_info(n))
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    feeds = {"input": np.random.default_rng(seed).random((1, 3, size, size), dtype=np.float32),
             "conf_thres": np.array([0.5], np.float32), "iou_thres": np.array([0.4], np.float32)}
    outs = sess.run(None, feeds)
    named = dict(zip([o.name for o in sess.get_outputs()], outs))
    heads = [named[n] for n in head_names]
    sc, bx, kp = decode_heads(heads)
    ok = True
    ref_s = np.concatenate([named[s] for s in sig], axis=1)
    ref_b = np.concatenate([named[b] for b in boxes], axis=1)
    ref_k = np.concatenate([named[k] for k in kps], axis=1)
    for tag, got, ref in (("score", sc, ref_s), ("box", bx, ref_b), ("kps", kp, ref_k)):
        d = np.abs(got - ref)
        print(f"{tag}: shape {got.shape} vs {ref.shape} max|diff|={d.max():.3e}")
        ok &= got.shape == ref.shape and d.max() < 1e-3
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", metavar="ONNX")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.verify:
        raise SystemExit(_verify(a.verify, a.size, a.seed))
    ap.print_help()
