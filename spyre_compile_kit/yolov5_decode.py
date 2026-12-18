"""CPU decode for the YOLOv5 kit models (yolov5_torch.YoloV5): raw Detect convs -> [B, 4+nc, N] (cx,cy,w,h in input pixels,
score = obj * class probability per class), the layout spyre_run_yolo11m_cut.postprocess() expects (per-class NMS).
Parameters (strides, anchors in pixels, nc) come from the model's decode.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def load_decode_cfg(model_dir) -> dict:
    return json.loads((Path(model_dir) / "decode.json").read_text(encoding="utf-8"))


def decode_heads(heads, cfg: dict) -> np.ndarray:
    nc, outs = int(cfg["nc"]), []
    for head, stride, anc in zip(heads, cfg["strides"], cfg["anchors_px"]):
        p = np.asarray(head, dtype=np.float32)
        b, c, h, w = p.shape
        na = len(anc)
        p = p.reshape(b, na, 5 + nc, h, w).transpose(0, 1, 3, 4, 2)               # [b,na,h,w,5+nc]
        gy, gx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        grid = np.stack([gx, gy], -1)[None, None]
        ag = np.asarray(anc, dtype=np.float32).reshape(1, na, 1, 1, 2)
        xy = (_sigmoid(p[..., 0:2]) * 2.0 - 0.5 + grid) * stride
        wh = (_sigmoid(p[..., 2:4]) * 2.0) ** 2 * ag
        sc = _sigmoid(p[..., 4:5]) * _sigmoid(p[..., 5:])
        outs.append(np.concatenate([xy, wh, sc], -1).reshape(b, -1, 4 + nc))
    return np.concatenate(outs, 1).transpose(0, 2, 1)                           # [b, 4+nc, N]
