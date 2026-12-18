#!/usr/bin/env python3
"""Isolated probes of the ops used by the plate OCR attention decoder, several formulations each.
Every probe: compile alone with sendnn, compare to CPU FP32 reference. Run inside the container.
Prints one JSON line per (probe, variant): cos / maxabs or the compile error."""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

G = torch.Generator().manual_seed(0)


def r(*s, scale=1.0):
    return torch.randn(*s, generator=G) * scale


def build():
    P = []  # (name, variant, fn, inputs)

    def add(name, variant, fn, *inputs):
        P.append((name, variant, fn, inputs))

    # softmax over 484 (attention weights) and over 33 (classes)
    x484 = r(1, 484, scale=3)
    add("softmax484", "builtin", lambda x: F.softmax(x, -1), x484)
    add("softmax484", "manual", lambda x: (lambda e: e / e.sum(-1, keepdim=True))(torch.exp(x - x.amax(-1, keepdim=True))), x484)
    add("softmax484", "manual_nomax", lambda x: (lambda e: e / e.sum(-1, keepdim=True))(torch.exp(x)), x484)
    add("softmax484", "manual_recip", lambda x: (lambda e: e * (1.0 / e.sum(-1, keepdim=True)))(torch.exp(x - x.amax(-1, keepdim=True))), x484)
    add("softmax484", "builtin_4d_dim1", lambda x: F.softmax(x.reshape(1, 484, 1, 1), 1).reshape(1, 484), x484)
    add("softmax484", "builtin_3d", lambda x: F.softmax(x.reshape(1, 1, 484), -1).reshape(1, 484), x484)
    x33 = r(1, 13, 33, scale=3)
    add("softmax33", "builtin", lambda x: F.softmax(x, -1), x33)
    add("softmax33", "manual", lambda x: (lambda e: e / e.sum(-1, keepdim=True))(torch.exp(x - x.amax(-1, keepdim=True))), x33)
    # split / sigmoid / clamp
    x1024 = r(1, 1024)
    add("split4", "torch.split", lambda x: torch.cat([t * 2 for t in torch.split(x, 256, 1)], 1), x1024)
    add("split4", "slices", lambda x: torch.cat([x[:, i * 256:(i + 1) * 256] * 2 for i in range(4)], 1), x1024)
    add("split4", "chunk", lambda x: torch.cat([t * 2 for t in x.chunk(4, 1)], 1), x1024)
    x256 = r(1, 256, scale=3)
    add("sigmoid", "builtin", torch.sigmoid, x256)
    add("sigmoid", "tanh_form", lambda x: 0.5 * torch.tanh(0.5 * x) + 0.5, x256)
    add("sigmoid", "exp_form", lambda x: 1.0 / (1.0 + torch.exp(-x)), x256)
    add("tanh", "builtin", torch.tanh, x256)
    add("clamp", "clamp", lambda x: torch.clamp(x, -10.0, 10.0), r(1, 256, scale=8))
    add("clamp", "relu_form", lambda x: 10.0 - F.relu(10.0 - (F.relu(x + 10.0) - 10.0)), r(1, 256, scale=8))
    add("clamp", "minimum_max", lambda x: torch.maximum(torch.minimum(x, torch.full_like(x, 10.0)), torch.full_like(x, -10.0)), r(1, 256, scale=8))
    add("clamp", "clamp_min_max_sep", lambda x: x.clamp(max=10.0).clamp(min=-10.0), r(1, 256, scale=8))
    # reductions
    add("gmaxpool", "amax", lambda x: x.amax(-1, keepdim=True), x33)
    add("gmaxpool", "max_values", lambda x: x.max(-1, keepdim=True).values, x33)
    add("gmaxpool", "maxpool1d", lambda x: F.max_pool1d(x, 33), x33)
    add("matmul", "builtin", lambda x: x @ torch.ones(33, 33).to(x.dtype), x33)
    add("matmul", "flatten_gemm", lambda x: (x.reshape(13, 33) @ torch.ones(33, 33).to(x.dtype)).reshape(1, 13, 33), x33)
    # gather of a constant table with argmax ids, cast
    add("argmax_cast", "argmax_int64", lambda x: x.argmax(2).to(torch.int64), x33)
    add("argmax_cast", "argmax_float", lambda x: x.argmax(2).to(x.dtype), x33)
    tbl = torch.arange(40.0) * 3
    add("gather", "index_select", lambda x: torch.index_select(tbl.to(x.dtype), 0, x.argmax(2).reshape(-1)).reshape(1, 13), x33)
    add("gather", "onehot_matmul", lambda x: (F.one_hot(x.argmax(2), 33).to(x.dtype) @ tbl[:33].to(x.dtype)[:, None]).reshape(1, 13), x33)
    # decoder-step glue
    c = r(1, 484, 1, 288)
    w = F.softmax(r(1, 484, scale=3), -1)
    add("attn_context", "mul_sum", lambda wt, enc: (wt.reshape(1, 484, 1, 1) * enc).sum((1, 2)), w, c)
    add("attn_context", "matmul", lambda wt, enc: (wt.reshape(1, 1, 484) @ enc.reshape(1, 484, 288)).reshape(1, 288), w, c)
    add("gemm544", "builtin", lambda x: x @ torch.ones(544, 256).to(x.dtype) * 0.01, r(1, 544))
    add("concat1", "builtin", lambda a, b: torch.cat([a, b], 1), r(1, 256), r(1, 288))
    add("onehot", "f.one_hot", lambda i: F.one_hot(i, 40).to(torch.float32), torch.tensor([7]))
    return P


class M(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *a):
        return self.fn(*a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sendnn")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    if a.backend == "sendnn":
        import torch_sendnn  # noqa: F401
    for name, var, fn, ins in build():
        if a.only and a.only not in name:
            continue
        row = {"probe": name, "variant": var}
        try:
            ref = fn(*ins).float()
            torch._dynamo.reset()
            m = torch.compile(M(fn).eval(), backend=a.backend, dynamic=False)
            dev_in = [t.half() if t.is_floating_point() else t for t in ins]
            with torch.no_grad():
                o = m(*dev_in).detach().cpu().float()
            row["cos"] = round(float(F.cosine_similarity(o.flatten(), ref.flatten(), dim=0)), 5)
            row["maxabs"] = round(float((o - ref).abs().max()), 4)
        except Exception as e:  # noqa: BLE001
            row["error"] = str(e).splitlines()[-1][:90]
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
