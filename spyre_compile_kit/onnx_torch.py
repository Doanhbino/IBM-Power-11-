#!/usr/bin/env python3
"""Tiny static ONNX -> PyTorch graph interpreter for the Spyre compile kit.

`OnnxGraphModule` replays a serialized ONNX node list (graph.json) with plain torch ops inside
`forward`, so torch.compile / torch_sendnn trace it like a hand-written module and the same module
runs on CPU for parity checks. Only the operators needed by the plate-OCR model are implemented;
an unsupported operator raises at construction time, never silently at run time.

Constants: float initializers with 1 element and integer initializers with <= 64 elements live in
`consts` (python scalars / lists); everything else is a buffer (fp16 for floats).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ONNX_FLOAT, ONNX_INT64, ONNX_INT32, ONNX_FLOAT16, ONNX_BOOL = 1, 7, 6, 10, 9


def _sym_pad(pads):
    """ONNX [top, left, bottom, right] -> (pad_h, pad_w) if symmetric else None."""
    t, l, b, r = pads
    return (t, l) if (t == b and l == r) else None


class OnnxGraphModule(nn.Module):
    def __init__(self, graph: dict, device="cpu") -> None:
        super().__init__()
        self.nodes = graph["nodes"]
        self.input_names = graph["inputs"]
        self.output_names = graph["outputs"]
        self.consts = graph["consts"]
        self.buf_map: dict[str, str] = {}
        for i, (name, spec) in enumerate(graph["weights"].items()):
            attr = f"w{i}_" + re.sub(r"\W", "_", name)[-48:]
            dt = {"float16": torch.float16, "float32": torch.float32, "int64": torch.int64, "int32": torch.int32}[spec["dtype"]]
            self.register_buffer(attr, torch.zeros(spec["shape"], dtype=dt, device=device))
            self.buf_map[name] = attr
        unsupported = sorted({n["op"] for n in self.nodes if n["op"] not in _OPS})
        if unsupported:
            raise NotImplementedError(f"unsupported ONNX ops: {unsupported}")

    def forward(self, *inputs):
        env: dict = dict(zip(self.input_names, inputs))
        cd = inputs[0].dtype
        for n in self.nodes:
            args = []
            for name in n["in"]:
                if name == "":
                    args.append(None)
                elif name in env:
                    args.append(env[name])
                elif name in self.consts:
                    args.append(self.consts[name])
                else:
                    args.append(getattr(self, self.buf_map[name]))
            res = _OPS[n["op"]](args, n["attrs"], n["out"], cd)
            if not isinstance(res, (tuple, list)):
                res = (res,)
            for name, val in zip(n["out"], res):
                env[name] = val
        outs = tuple(env[o] for o in self.output_names)
        return outs if len(outs) > 1 else outs[0]


def _ints(v):
    return [int(x) for x in v] if isinstance(v, (list, tuple)) else [int(v)]


def _conv(a, at, out, cd):
    x, w = a[0], a[1]
    b = a[2] if len(a) > 2 else None
    pads = at.get("pads", [0, 0, 0, 0])
    sym = _sym_pad(pads)
    if sym is None:
        x = F.pad(x, (pads[1], pads[3], pads[0], pads[2]))
        sym = (0, 0)
    if (tuple(w.shape[2:]) == (1, 1) and x.dim() == 4 and x.shape[0] == 1 and x.shape[3] == 1
            and tuple(at.get("strides", [1, 1])) == (1, 1) and sym == (0, 0) and int(at.get("group", 1)) == 1):
        # 1x1 Conv on a [1,C,H,1] tensor is left to the CPU by torch_sendnn (measured: 7.6 ms _slow_conv2d on the
        # plate encoder's last layer). Same math as a const-weight 2D matmul, which compiles on the card.
        co, ci = w.shape[0], w.shape[1]
        y = w.reshape(co, ci) @ x.reshape(ci, x.shape[2])
        if b is not None:
            y = y + b.reshape(co, 1)
        return y.reshape(1, co, x.shape[2], 1)
    return F.conv2d(x, w, b, stride=tuple(at.get("strides", [1, 1])), padding=sym,
                    dilation=tuple(at.get("dilations", [1, 1])), groups=int(at.get("group", 1)))


def _maxpool(a, at, out, cd):
    x = a[0]
    pads = at.get("pads", [0, 0, 0, 0])
    sym = _sym_pad(pads)
    if sym is None:
        x = F.pad(x, (pads[1], pads[3], pads[0], pads[2]), value=float("-inf"))
        sym = (0, 0)
    return F.max_pool2d(x, tuple(at["kernel_shape"]), tuple(at.get("strides", [1, 1])), sym, ceil_mode=bool(at.get("ceil_mode", 0)))


def _avgpool(a, at, out, cd):
    x = a[0]
    pads = at.get("pads", [0, 0, 0, 0])
    sym = _sym_pad(pads)
    if sym is None:
        raise NotImplementedError("asymmetric AveragePool padding")
    k = tuple(at["kernel_shape"])
    st = tuple(at.get("strides", [1, 1]))
    cip = bool(at.get("count_include_pad", 0))
    if sym != (0, 0) and not at.get("ceil_mode", 0) and x.dim() == 4:
        # F.avg_pool2d with padding returns zeros on Spyre (measured on card, plate_ocr_v5_enc, cos 0.0).
        # Depthwise Conv with an all-ones kernel compiles and is exact (cos 1.0, probe spyre_probe_avgpool.py);
        # divide by the window size (count_include_pad) or by the per-position count of valid elements.
        n, c, h, w = x.shape
        ker = torch.ones((c, 1) + k, dtype=x.dtype, device=x.device)
        ssum = F.conv2d(x, ker, None, st, sym, 1, c)
        if cip:
            return ssum * (1.0 / (k[0] * k[1]))

        def inv(size, kk, ss, pp, osz):
            return [1.0 / sum(1 for t in range(kk) if 0 <= o * ss - pp + t < size) for o in range(osz)]

        ih = torch.tensor(inv(h, k[0], st[0], sym[0], ssum.shape[2]), dtype=x.dtype, device=x.device)
        iw = torch.tensor(inv(w, k[1], st[1], sym[1], ssum.shape[3]), dtype=x.dtype, device=x.device)
        return ssum * (ih[:, None] * iw[None, :])
    return F.avg_pool2d(x, k, st, sym, ceil_mode=bool(at.get("ceil_mode", 0)), count_include_pad=cip)


def _gemm(a, at, out, cd):
    A, B = a[0], a[1]
    C = a[2] if len(a) > 2 else None
    if at.get("transA", 0):
        A = A.t()
    alpha, beta = float(at.get("alpha", 1.0)), float(at.get("beta", 1.0))
    y = F.linear(A, B, None) if at.get("transB", 0) else A @ B
    if alpha != 1.0:
        y = y * alpha
    if C is not None:
        y = y + (C * beta if beta != 1.0 else C)
    return y


def _reshape(a, at, out, cd):
    x, shape = a[0], _ints(a[1])
    shape = [x.shape[i] if s == 0 else s for i, s in enumerate(shape)]
    return x.reshape(shape)


def _split(a, at, out, cd):
    x, axis = a[0], int(at.get("axis", 0))
    if len(a) > 1 and a[1] is not None:
        sizes = _ints(a[1])
    elif "split" in at:
        sizes = _ints(at["split"])
    else:
        sizes = [x.shape[axis] // len(out)] * len(out)
    return torch.split(x, sizes, dim=axis)


def _unsqueeze(a, at, out, cd):
    x = a[0]
    axes = _ints(a[1]) if len(a) > 1 else _ints(at["axes"])
    nd = x.dim() + len(axes)
    for ax in sorted(ax + nd if ax < 0 else ax for ax in axes):
        x = x.unsqueeze(ax)
    return x


def _squeeze(a, at, out, cd):
    x = a[0]
    axes = _ints(a[1]) if len(a) > 1 and a[1] is not None else (_ints(at["axes"]) if "axes" in at else None)
    if axes is None:
        return x.squeeze()
    for ax in sorted((ax + x.dim() if ax < 0 else ax for ax in axes), reverse=True):
        x = x.squeeze(ax)
    return x


def _reducesum(a, at, out, cd):
    x = a[0]
    axes = _ints(a[1]) if len(a) > 1 and a[1] is not None else None
    if axes is None:
        return x if at.get("noop_with_empty_axes", 0) else x.sum()
    return x.sum(dim=tuple(axes), keepdim=bool(at.get("keepdims", 1)))


def _minmax(is_min):
    def f(a, at, out, cd):
        y = a[0]
        for o in a[1:]:
            if isinstance(o, (int, float)):
                y = torch.clamp(y, max=float(o)) if is_min else torch.clamp(y, min=float(o))
            else:
                y = torch.minimum(y, o) if is_min else torch.maximum(y, o)
        return y
    return f


def _onehot(a, at, out, cd):
    idx, depth, values = a[0], int(_ints(a[1])[0]), a[2]
    off, on = (float(values[0]), float(values[1])) if isinstance(values, (list, tuple)) else (0.0, 1.0)
    oh = F.one_hot(idx, depth).to(cd)
    if (off, on) != (0.0, 1.0):
        oh = oh * (on - off) + off
    return oh


def _cast(a, at, out, cd):
    to = int(at["to"])
    x = a[0]
    if to == ONNX_FLOAT or to == ONNX_FLOAT16:
        return x.to(cd)
    if to in (ONNX_INT64, ONNX_INT32):
        return x.to(torch.int64)
    if to == ONNX_BOOL:
        return x.to(torch.bool)
    raise NotImplementedError(f"Cast to {to}")


def _gather(a, at, out, cd):
    data, idx, axis = a[0], a[1], int(at.get("axis", 0))
    if isinstance(data, (list, tuple)):
        data = torch.tensor(data, dtype=torch.int64, device=idx.device)
    if isinstance(idx, (list, tuple)):
        idx = torch.tensor(idx, dtype=torch.int64, device=data.device)
    flat = torch.index_select(data, axis, idx.reshape(-1))
    shape = list(data.shape[:axis]) + list(idx.shape) + list(data.shape[axis + 1:])
    return flat.reshape(shape)


_OPS = {
    "Conv": _conv,
    "Relu": lambda a, at, o, cd: F.relu(a[0]),
    "Sigmoid": lambda a, at, o, cd: torch.sigmoid(a[0]),
    "Tanh": lambda a, at, o, cd: torch.tanh(a[0]),
    "Softmax": lambda a, at, o, cd: F.softmax(a[0], dim=int(at.get("axis", -1))),
    "MaxPool": _maxpool,
    "AveragePool": _avgpool,
    "GlobalMaxPool": lambda a, at, o, cd: a[0].amax(dim=tuple(range(2, a[0].dim())), keepdim=True),
    "Concat": lambda a, at, o, cd: torch.cat(a, dim=int(at["axis"])),
    "Transpose": lambda a, at, o, cd: a[0].permute(*at["perm"]),
    "Reshape": _reshape,
    "Add": lambda a, at, o, cd: a[0] + a[1],
    "Sub": lambda a, at, o, cd: a[0] - a[1],
    "Mul": lambda a, at, o, cd: a[0] * a[1],
    "Div": lambda a, at, o, cd: a[0] / a[1],
    "Min": _minmax(True),
    "Max": _minmax(False),
    "Gemm": _gemm,
    "MatMul": lambda a, at, o, cd: torch.matmul(a[0], a[1]),
    "ReduceSum": _reducesum,
    "Unsqueeze": _unsqueeze,
    "Squeeze": _squeeze,
    "Split": _split,
    "ArgMax": lambda a, at, o, cd: torch.argmax(a[0], dim=int(at.get("axis", 0)), keepdim=bool(at.get("keepdims", 1))),
    "OneHot": _onehot,
    "Cast": _cast,
    "Gather": _gather,
}


def load_graph(model_dir: Path, device="cpu", weights_path=None) -> OnnxGraphModule:
    graph = json.loads((Path(model_dir) / "graph.json").read_text(encoding="utf-8"))
    model = OnnxGraphModule(graph, device=device)
    if weights_path is not None and device != "meta" and Path(weights_path).is_file():
        state = torch.load(str(weights_path), map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
    return model.eval()
