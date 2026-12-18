#!/usr/bin/env python3
"""Plate OCR decoder attention chain, one step: tanh(conv+bias)*v -> channel reduce -> softmax(484) -> context.
All reduce x softmax x context formulations are compiled as a chain (op-in-isolation results did not predict
chain behaviour). Run inside the container. Output: one JSON line per combination."""
from __future__ import annotations

import argparse
import itertools
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

G = torch.Generator().manual_seed(0)
conv = torch.randn(1, 288, 484, 1, generator=G)          # Attention_0 Conv2D output
bias = torch.randn(1, 288, 1, 1, generator=G) * 0.3
v = torch.randn(1, 288, 1, 1, generator=G) * 0.3
enc = torch.randn(1, 484, 1, 288, generator=G)           # encoder features [1,484,1,288]


def ref(conv, bias, v, enc):
    t = torch.tanh(conv + bias) * v                       # [1,288,484,1]
    s = t.sum(1).reshape(1, 484)
    w = F.softmax(s, -1)
    return (w.reshape(1, 484, 1, 1) * enc).sum((1, 2))    # [1,288]


def reduce_a(t):   # original: transpose to [1,484,1,288], sum last axis
    return t.permute(0, 2, 3, 1).sum(3).reshape(1, 484)


def reduce_b(t):   # sum over channel dim directly
    return t.sum(1).reshape(1, 484)


SM = {
    "sm2d": lambda s: F.softmax(s, -1),
    "sm3d": lambda s: F.softmax(s.reshape(1, 1, 484), -1).reshape(1, 484),
}


def ctx_mm2d(w, e):
    return w.reshape(1, 484) @ e.reshape(484, 288)


def ctx_mm2dT(w, e):
    return (e.reshape(484, 288).t() @ w.reshape(484, 1)).reshape(1, 288)


def ctx_mulsum2d(w, e):
    return (w.reshape(484, 1) * e.reshape(484, 288)).sum(0, keepdim=True)


def ctx_chunks(w, e):
    e2, w2 = e.reshape(484, 288), w.reshape(484, 1)
    out = None
    for i in range(4):
        p = (w2[i * 121:(i + 1) * 121] * e2[i * 121:(i + 1) * 121]).sum(0, keepdim=True)
        out = p if out is None else out + p
    return out


def ctx_pad8(w, e):
    return (w.reshape(1, 484).expand(8, 484).contiguous() @ e.reshape(484, 288))[:1]


def ctx_mm2d_contig(w, e):
    return w.reshape(484, 1).t().contiguous() @ e.reshape(484, 288).contiguous()


CTX = {"mm2d": ctx_mm2d, "mm2dT": ctx_mm2dT, "mulsum2d": ctx_mulsum2d, "chunks4": ctx_chunks,
       "pad8": ctx_pad8, "mm2d_contig": ctx_mm2d_contig}
RED = {"red_transpose": reduce_a, "red_chan": reduce_b}


class Chain(nn.Module):
    def __init__(self, red, sm, cx, stop):
        super().__init__()
        self.red, self.sm, self.cx, self.stop = red, sm, cx, stop

    def forward(self, conv, bias, v, enc):
        t = torch.tanh(conv + bias) * v
        s = RED[self.red](t)
        if self.stop == "reduce":
            return s
        w = SM[self.sm](s)
        if self.stop == "softmax":
            return w
        return CTX[self.cx](w, enc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sendnn")
    a = ap.parse_args()
    if a.backend == "sendnn":
        import torch_sendnn  # noqa: F401
    ins = (conv, bias, v, enc)
    r_full = ref(*ins)
    t = torch.tanh(conv + bias) * v
    r_red, r_sm = t.sum(1).reshape(1, 484), F.softmax(t.sum(1).reshape(1, 484), -1)
    combos = [("red_transpose", "sm2d", None, "reduce"), ("red_chan", "sm2d", None, "reduce"),
              ("red_transpose", "sm2d", None, "softmax"), ("red_transpose", "sm3d", None, "softmax"),
              ("red_chan", "sm2d", None, "softmax"), ("red_chan", "sm3d", None, "softmax")]
    combos += [(r, s, c, "ctx") for r, s, c in itertools.product(RED, SM, CTX)]
    for red, sm, cx, stop in combos:
        row = {"stop": stop, "reduce": red, "softmax": sm, "ctx": cx}
        try:
            m = Chain(red, sm, cx, stop).eval()
            want = {"reduce": r_red, "softmax": r_sm, "ctx": r_full}[stop]
            torch._dynamo.reset()
            c = torch.compile(m, backend=a.backend, dynamic=False)
            with torch.no_grad():
                o = c(*[x.half() for x in ins]).detach().cpu().float()
            row["cos"] = round(float(F.cosine_similarity(o.flatten(), want.flatten(), dim=0)), 5)
            row["maxabs"] = round(float((o - want).abs().max()), 4)
        except Exception as e:  # noqa: BLE001
            row["error"] = str(e).splitlines()[-1][:80]
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
