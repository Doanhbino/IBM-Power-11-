#!/usr/bin/env python3
"""Which formulation of AveragePool(k3,s1,pad1,count_include_pad=0) compiles AND is correct on Spyre?
Each variant is compiled alone on [1,C,22,22] and compared to CPU F.avg_pool2d. Run inside the container."""
from __future__ import annotations

import argparse
import json
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


def inv_count(h, w, dtype):
    def one(n):
        v = [1.0 / 3.0] * n
        v[0] = v[-1] = 0.5
        return v
    return torch.tensor(one(h), dtype=dtype)[:, None] * torch.tensor(one(w), dtype=dtype)[None, :]


class V(nn.Module):
    def __init__(self, kind, c):
        super().__init__()
        self.kind, self.c = kind, c

    def forward(self, x):
        k = self.kind
        n, c, h, w = x.shape
        inv = inv_count(h, w, x.dtype)
        if k == "builtin_pad":
            return F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        if k == "builtin_nopad_on_cat_pad":
            z = x.new_zeros(n, c, h, 1)
            y = torch.cat([z, x, z], 3)
            z2 = x.new_zeros(n, c, 1, w + 2)
            y = torch.cat([z2, y, z2], 2)
            return F.avg_pool2d(y, 3, 1, 0) * 9.0 * inv
        if k == "dw_conv":
            ker = x.new_ones(c, 1, 3, 3)
            return F.conv2d(x, ker, None, 1, 1, 1, c) * inv
        if k == "reshape_conv":
            ker = x.new_ones(1, 1, 3, 3)
            y = F.conv2d(x.reshape(n * c, 1, h, w), ker, None, 1, 1)
            return y.reshape(n, c, h, w) * inv
        if k == "dense_conv":
            ker = torch.eye(c, dtype=x.dtype)[:, :, None, None] * x.new_ones(1, 1, 3, 3)
            return F.conv2d(x, ker, None, 1, 1) * inv
        if k == "slices":
            z = x.new_zeros(n, c, h, 1)
            y = torch.cat([z, x, z], 3)
            z2 = x.new_zeros(n, c, 1, w + 2)
            y = torch.cat([z2, y, z2], 2)
            s = None
            for i in range(3):
                for j in range(3):
                    t = y[:, :, i:i + h, j:j + w]
                    s = t if s is None else s + t
            return s * inv
        raise ValueError(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sendnn")
    ap.add_argument("--channels", type=int, nargs="+", default=[192, 256, 288])
    a = ap.parse_args()
    if a.backend == "sendnn":
        import torch_sendnn  # noqa: F401
    torch.manual_seed(0)
    res = []
    for c in a.channels:
        x = torch.randn(1, c, 22, 22)
        ref = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        for kind in ["builtin_pad", "builtin_nopad_on_cat_pad", "dw_conv", "reshape_conv", "dense_conv", "slices"]:
            row = {"C": c, "variant": kind}
            try:
                torch._dynamo.reset()
                m = torch.compile(V(kind, c).eval(), backend=a.backend, dynamic=False)
                with torch.no_grad():
                    o = m(x.half()).detach().cpu().float()
                row["cos"] = round(float(F.cosine_similarity(o.flatten(), ref.flatten(), dim=0)), 5)
                row["maxabs"] = round(float((o - ref).abs().max()), 4)
            except Exception as e:  # noqa: BLE001
                row["error"] = str(e).splitlines()[-1][:90]
            print(json.dumps(row), flush=True)
            res.append(row)


if __name__ == "__main__":
    sys.exit(main())
