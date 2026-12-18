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
        self.nodes = self._fuse_layernorm(self.nodes, self.consts)
        unsupported = sorted({n["op"] for n in self.nodes if n["op"] not in _OPS})
        if unsupported:
            raise NotImplementedError(f"unsupported ONNX ops: {unsupported}")

    @staticmethod
    def _fuse_layernorm(nodes, consts):
        """ReduceMean,Sub,Pow,ReduceMean,Add(eps),Sqrt,Div,Mul(gamma),Add(beta) -> one LayerNorm node.
        The spelled-out form is pattern-matched by the Spyre compiler and aborts (fillLayerNormSubgraphConstAttr,
        measured on RT-DETR AIFI); F.layer_norm is the supported form."""
        pat = ["ReduceMean", "Sub", "Pow", "ReduceMean", "Add", "Sqrt", "Div", "Mul", "Add"]
        out, i = [], 0
        while i < len(nodes):
            w = nodes[i:i + 9]
            if [n["op"] for n in w] == pat:
                x = w[0]["in"][0]
                ok = (w[0]["attrs"].get("axes") in ([-1], [w[0]["attrs"].get("axes", [0])[0]]) and w[1]["in"] == [x, w[0]["out"][0]]
                      and w[2]["in"][0] == w[1]["out"][0] and w[3]["in"] == [w[2]["out"][0]] and w[4]["in"][0] == w[3]["out"][0]
                      and w[5]["in"] == [w[4]["out"][0]] and w[6]["in"] == [w[1]["out"][0], w[5]["out"][0]]
                      and w[7]["in"][0] == w[6]["out"][0] and w[8]["in"][0] == w[7]["out"][0]
                      and isinstance(consts.get(w[4]["in"][1]), float) and consts.get(w[2]["in"][1]) == 2.0)
                if ok:
                    out.append({"op": "LayerNormFused", "in": [x, w[7]["in"][1], w[8]["in"][1]],
                                "attrs": {"eps": consts[w[4]["in"][1]], "axis": w[0]["attrs"]["axes"][0]}, "out": w[8]["out"]})
                    i += 9
                    continue
            out.append(nodes[i]); i += 1
        return out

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
        return outs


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
    if shape[0] == 1 and -1 not in shape:
        prod = 1
        for d in shape:
            prod *= d
        if x.numel() != prod:  # batch dim baked as 1 in the ONNX (traced at batch 1): let it follow the input batch
            shape[0] = -1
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


def _reducemean(a, at, out, cd):
    x = a[0]
    axes = at.get("axes")
    if axes is None and len(a) > 1 and a[1] is not None:
        axes = a[1]
    axes = tuple(_ints(axes)) if axes is not None else tuple(range(x.dim()))
    return x.mean(dim=axes, keepdim=bool(at.get("keepdims", 1)))


def _slice(a, at, out, cd):
    x = a[0]
    starts, ends = _ints(a[1]), _ints(a[2])
    axes = _ints(a[3]) if len(a) > 3 and a[3] is not None else list(range(len(starts)))
    steps = _ints(a[4]) if len(a) > 4 and a[4] is not None else [1] * len(starts)
    for s0, e0, ax, st in zip(starts, ends, axes, steps):
        n = x.shape[ax]
        e0 = min(e0, n)
        s0 = s0 if s0 >= 0 else s0 + n
        x = x.narrow(ax, s0, e0 - s0) if st == 1 else x.index_select(ax, torch.arange(s0, e0, st, device=x.device))
    return x


def _resize_nearest(a, at, out, cd):
    # integer nearest upsampling via expand+reshape (avoids interpolate lowering)
    x = a[0]
    scales = a[2] if len(a) > 2 and a[2] is not None else None
    sc = [float(v) for v in scales] if scales is not None and len(scales) else None
    if sc is None or at.get("mode", "nearest") != "nearest" or any(v != int(v) for v in sc):
        raise NotImplementedError("Resize: only integer nearest scales")
    n, c, h, w = x.shape
    sh, sw = int(sc[2]), int(sc[3])
    y = x.reshape(n, c, h, 1, w, 1).expand(n, c, h, sh, w, sw)
    return y.reshape(n, c, h * sh, w * sw)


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


def _concat(a, axis):
    # batch-1 constants (initial LSTM state, start token) are concatenated with batch-B tensors: expand them.
    ax = axis % a[0].dim()
    if len({t.shape[0] for t in a}) > 1 and ax != 0:
        bsz = max(t.shape[0] for t in a)
        a = [t.expand(bsz, *t.shape[1:]) if t.shape[0] == 1 else t for t in a]
    return torch.cat(a, dim=ax)


def _matmul(x, y):
    """4D activation x activation matmul with several heads -> per-head 2D matmuls
    (batched form fails/miscompiles on Spyre; per-head 2D matmul is the pattern that works)."""
    if x.ndim == 4 and y.ndim == 4 and x.shape[0] == 1 and y.shape[0] == 1 and x.shape[1] > 1 and x.shape[1] == y.shape[1]:
        return torch.stack([x[0, h].contiguous() @ y[0, h].contiguous() for h in range(x.shape[1])], dim=0).unsqueeze(0)
    return torch.matmul(x, y)


def _layernorm_fused(a, at, out, cd):
    x = a[0]
    ax = int(at["axis"]) % x.dim()
    last = x.dim() - 1
    if ax != last:
        x = x.transpose(ax, last)
    y = F.layer_norm(x, (x.shape[-1],), a[1].reshape(-1), a[2].reshape(-1), float(at["eps"]))
    return y.transpose(ax, last) if ax != last else y


_OPS = {
    "LayerNormFused": _layernorm_fused,
    "ReduceMean": _reducemean,
    "Slice": _slice,
    "Resize": _resize_nearest,
    "Erf": lambda a, at, o, cd: torch.erf(a[0]),
    "Sqrt": lambda a, at, o, cd: torch.sqrt(a[0]),
    "Pow": lambda a, at, o, cd: torch.pow(a[0], float(a[1])),
    "Conv": _conv,
    "Relu": lambda a, at, o, cd: F.relu(a[0]),
    "Sigmoid": lambda a, at, o, cd: torch.sigmoid(a[0]),
    "Tanh": lambda a, at, o, cd: torch.tanh(a[0]),
    "Softmax": lambda a, at, o, cd: F.softmax(a[0], dim=int(at.get("axis", -1))),
    "MaxPool": _maxpool,
    "AveragePool": _avgpool,
    "GlobalMaxPool": lambda a, at, o, cd: a[0].amax(dim=tuple(range(2, a[0].dim())), keepdim=True),
    "Concat": lambda a, at, o, cd: _concat(a, int(at["axis"])),
    "Transpose": lambda a, at, o, cd: a[0].permute(*at["perm"]),
    "Reshape": _reshape,
    "Add": lambda a, at, o, cd: a[0] + a[1],
    "Sub": lambda a, at, o, cd: a[0] - a[1],
    "Mul": lambda a, at, o, cd: a[0] * a[1],
    "Div": lambda a, at, o, cd: a[0] / a[1],
    "Min": _minmax(True),
    "Max": _minmax(False),
    "Gemm": _gemm,
    "MatMul": lambda a, at, o, cd: _matmul(a[0], a[1]),
    "ReduceSum": _reducesum,
    "Unsqueeze": _unsqueeze,
    "Squeeze": _squeeze,
    "Split": _split,
    "ArgMax": lambda a, at, o, cd: torch.argmax(a[0], dim=int(at.get("axis", 0)), keepdim=bool(at.get("keepdims", 1))),
    "OneHot": _onehot,
    "Cast": _cast,
    "Gather": _gather,
}


def segment_io(model: "OnnxGraphModule", lo: int, hi: int):
    """Tensor names a node segment [lo, hi) must be fed with / must return so the full graph can be run as segments."""
    nodes = model.nodes
    produced_in = {o for n in nodes[lo:hi] for o in n["out"]}
    before = set(model.input_names) | {o for n in nodes[:lo] for o in n["out"]}
    seg_in = []
    for n in nodes[lo:hi]:
        for t in n["in"]:
            if t in before and t not in produced_in and t not in seg_in:
                seg_in.append(t)
    later = {t for n in nodes[hi:] for t in n["in"]} | set(model.output_names)
    seg_out = [o for n in nodes[lo:hi] for o in n["out"] if o in later]
    return seg_in, seg_out


def make_segment(model_dir: Path, lo: int, hi: int, weights_path=None):
    """Sub-module running nodes [lo, hi) of a kit graph; inputs/outputs from segment_io."""
    full = load_graph(model_dir, "cpu", weights_path)
    ins, outs = segment_io(full, lo, hi)
    full.nodes = full.nodes[lo:hi]
    full.input_names, full.output_names = ins, outs
    return full


def load_graph(model_dir: Path, device="cpu", weights_path=None) -> OnnxGraphModule:
    graph = json.loads((Path(model_dir) / "graph.json").read_text(encoding="utf-8"))
    model = OnnxGraphModule(graph, device=device)
    if weights_path is not None and device != "meta" and Path(weights_path).is_file():
        state = torch.load(str(weights_path), map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
    return model.eval()
