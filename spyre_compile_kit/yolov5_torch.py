"""Spec-driven YOLOv5 (v6.x: Conv/C3/SPPF/Upsample/Concat/Detect) with BatchNorm folded into the convs.

`graph.json` of a kit model holds the layer spec written by scripts/spyre_gen_yolov5_pt.py; weights are the fused
conv weights/biases (fp16). forward() returns the raw Detect convolutions [B, na*(5+nc), H/s, W/s] for each stride: the
box decode (sigmoid, grid, anchors) and NMS run on the CPU (yolov5_decode.py), same cut as the other detectors in the kit."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn


class Conv(nn.Module):
    def __init__(self, c1, c2, k, s, p):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p, bias=True)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.conv(x))


def _conv(d):
    return Conv(d["c1"], d["c2"], d["k"], d["s"], d["p"])


class Bottleneck(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.cv1, self.cv2, self.add = _conv(d["cv1"]), _conv(d["cv2"]), bool(d["add"])

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C3(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.cv1, self.cv2, self.cv3 = _conv(d["cv1"]), _conv(d["cv2"]), _conv(d["cv3"])
        self.m = nn.Sequential(*[Bottleneck(b) for b in d["m"]])

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class SPPF(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.cv1, self.cv2 = _conv(d["cv1"]), _conv(d["cv2"])
        self.m = nn.MaxPool2d(d["k"], 1, d["k"] // 2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


class Upsample(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.scale = int(d["scale"])

    def forward(self, x):
        return nn.functional.interpolate(x, scale_factor=self.scale, mode="nearest")


class Concat(nn.Module):
    def forward(self, xs):
        return torch.cat(xs, 1)


class Detect(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.m = nn.ModuleList(nn.Conv2d(c["c1"], c["c2"], 1, 1, 0, bias=True) for c in d["convs"])

    def forward(self, xs):
        return [m(x) for m, x in zip(self.m, xs)]


class YoloV5(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.froms = [l["f"] for l in spec["layers"]]
        mods = []
        for l in spec["layers"]:
            t = l["t"]
            mods.append(Conv(**{k: l["conv"][k] for k in ("c1", "c2", "k", "s", "p")}) if t == "Conv" else
                        C3(l) if t == "C3" else SPPF(l) if t == "SPPF" else Upsample(l) if t == "Upsample" else
                        Concat() if t == "Concat" else Detect(l))
        self.layers = nn.ModuleList(mods)

    def forward(self, x):
        ys = []
        for mod, f in zip(self.layers, self.froms):
            if isinstance(mod, (Concat, Detect)):
                inp = [ys[j] if j != -1 else x for j in f] if isinstance(f, list) else ys[f]
                x = mod(inp)
            else:
                x = mod(x if f == -1 else ys[f])
            ys.append(x)
        return tuple(x)


def load_graph(model_dir, device="cpu", weights_path=None):
    mdir = Path(model_dir)
    model = YoloV5(json.loads((mdir / "graph.json").read_text(encoding="utf-8")))
    if weights_path is not None and device != "meta" and Path(weights_path).is_file():
        model.load_state_dict(torch.load(str(weights_path), map_location=device, weights_only=True), strict=True)
    return model.to(device).half().eval()      # kit convention: fp16 model; callers use .float() for the CPU reference
