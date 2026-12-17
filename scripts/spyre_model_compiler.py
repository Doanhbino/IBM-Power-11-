#!/usr/bin/env python3
"""Static ONNX Layer Auditor & Offline Zero-Dependency PyTorch FP16 Exporter for IBM Spyre.

Design goals:
1. STRICTLY COMPILE / STATIC ANALYSIS ONLY (NO inference execution on data):
   - Uses ONNX protobuf inspection + static constant-metadata folding + PyTorch `meta` device
     shape propagation (`torch.device("meta")`) to compute exact layer shapes, MACs/GFLOPs,
     parameter memory (FP32 vs FP16 vs Spyre 64 MB L3 scratchpad), and Spyre `torch_sendnn`
     operator compatibility.
2. ZERO EXTERNAL DEPENDENCIES ON SPYRE CONTAINER:
   - Container `registry.redhat.io/rhaiis/vllm-spyre-rhel9:3.3` is offline (no PyPI, no `onnx`
     or `onnx2torch`). This tool transpiles each target ONNX graph (and partitioned static
     subgraphs) into standalone pure-PyTorch `nn.Module` source (`model.py`) + FP16 state_dict
     (`weights_fp16.pt`) + `manifest.json` requiring ONLY `import torch`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn.functional as F


# Operator classification for Spyre torch_sendnn (offline FP16 static graph compiler)
OP_CATEGORIES: dict[str, str] = {
    "Conv": "Compute_MAC",
    "MatMul": "Compute_MAC",
    "Gemm": "Compute_MAC",
    "BatchNormalization": "Normalization",
    "LayerNormalization": "Normalization",
    "VsxLayerNorm": "Custom_CPU_Op",
    "Relu": "Activation",
    "PRelu": "Activation",
    "Sigmoid": "Activation",
    "Softmax": "Activation",
    "Erf": "Activation",
    "MaxPool": "Spatial_Pool_Interp",
    "AveragePool": "Spatial_Pool_Interp",
    "Resize": "Spatial_Pool_Interp",
    "GridSample": "Deformable_Sampling",
    "TopK": "Dynamic_Selection",
    "NonMaxSuppression": "Dynamic_Selection",
    "GatherND": "Dynamic_Selection",
    "ScatterND": "Dynamic_Selection",
    "Where": "Conditional_Select",
    "Range": "Dynamic_Selection",
    "QuantizeLinear": "INT8_QDQ",
    "DequantizeLinear": "INT8_QDQ",
}

SPYRE_MUST_CUT_OPS = {"NonMaxSuppression", "GatherND", "VsxLayerNorm", "QuantizeLinear", "DequantizeLinear"}
SPYRE_PROBE_VERIFY_OPS = {"GridSample", "TopK", "ScatterND", "GatherElements", "Where"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_ident(name: str, prefix: str = "t") -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"{prefix}_{cleaned}"
    return cleaned


def get_attrs(node: onnx.NodeProto) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for a in node.attribute:
        val = onnx.helper.get_attribute_value(a)
        if isinstance(val, bytes):
            val = val.decode("utf-8", errors="replace")
        out[a.name] = val
    return out


def extract_subgraph_nodes(
    model: onnx.ModelProto,
    output_names: list[str] | None = None,
) -> tuple[list[onnx.NodeProto], list[str]]:
    """Backward-slice the ONNX DAG to keep only nodes needed for `output_names`."""
    target_outputs = output_names or [o.name for o in model.graph.output]
    producer: dict[str, int] = {}
    for idx, node in enumerate(model.graph.node):
        for o in node.output:
            if o:
                producer[o] = idx

    needed_nodes: set[int] = set()
    stack = list(target_outputs)
    visited_tensors: set[str] = set()
    while stack:
        t = stack.pop()
        if not t or t in visited_tensors:
            continue
        visited_tensors.add(t)
        if t in producer:
            n_idx = producer[t]
            if n_idx not in needed_nodes:
                needed_nodes.add(n_idx)
                for inp in model.graph.node[n_idx].input:
                    if inp:
                        stack.append(inp)

    ordered = [model.graph.node[i] for i in sorted(needed_nodes)]
    return ordered, target_outputs


def fuse_conv_bn(
    nodes: list[onnx.NodeProto],
    initializers: dict[str, np.ndarray],
    graph_outputs: set[str],
) -> tuple[list[onnx.NodeProto], dict[str, np.ndarray], int]:
    """Algebraically fuse Conv + BatchNormalization into a single FP32 Conv before FP16 cast."""
    consumers: Counter[str] = Counter()
    for n in nodes:
        for inp in n.input:
            if inp:
                consumers[inp] += 1

    conv_by_out: dict[str, int] = {}
    for idx, n in enumerate(nodes):
        if n.op_type == "Conv" and len(n.output) == 1:
            out_name = n.output[0]
            if consumers[out_name] == 1 and out_name not in graph_outputs:
                conv_by_out[out_name] = idx

    new_inits = dict(initializers)
    skip_indices: set[int] = set()
    replacements: dict[int, onnx.NodeProto] = {}
    fused_count = 0

    for idx, n in enumerate(nodes):
        if n.op_type != "BatchNormalization" or len(n.input) < 5:
            continue
        x_name, scale_name, b_name, mean_name, var_name = n.input[:5]
        if x_name not in conv_by_out:
            continue
        if not all(k in new_inits for k in (scale_name, b_name, mean_name, var_name)):
            continue
        c_idx = conv_by_out[x_name]
        conv = nodes[c_idx]
        if len(conv.input) < 2 or conv.input[1] not in new_inits:
            continue

        w = new_inits[conv.input[1]].astype(np.float64)
        c_out = w.shape[0]
        if len(conv.input) >= 3 and conv.input[2] and conv.input[2] in new_inits:
            bias = new_inits[conv.input[2]].astype(np.float64)
        else:
            bias = np.zeros((c_out,), dtype=np.float64)

        attrs = get_attrs(n)
        eps = float(attrs.get("epsilon", 1e-5))
        scale = new_inits[scale_name].astype(np.float64).reshape(c_out)
        bn_b = new_inits[b_name].astype(np.float64).reshape(c_out)
        mean = new_inits[mean_name].astype(np.float64).reshape(c_out)
        var = new_inits[var_name].astype(np.float64).reshape(c_out)

        factor = scale / np.sqrt(var + eps)
        w_fused = (w * factor.reshape((-1,) + (1,) * (w.ndim - 1))).astype(np.float32)
        b_fused = ((bias - mean) * factor + bn_b).astype(np.float32)

        w_new_name = f"{conv.input[1]}__bn_fused_{idx}"
        b_new_name = f"{conv.input[1]}__bn_bias_{idx}"
        new_inits[w_new_name] = w_fused
        new_inits[b_new_name] = b_fused

        fused_conv = onnx.NodeProto()
        fused_conv.CopyFrom(conv)
        del fused_conv.input[:]
        fused_conv.input.extend([conv.input[0], w_new_name, b_new_name])
        del fused_conv.output[:]
        fused_conv.output.append(n.output[0])

        replacements[c_idx] = fused_conv
        skip_indices.add(idx)
        fused_count += 1

    out_nodes: list[onnx.NodeProto] = []
    for idx, n in enumerate(nodes):
        if idx in skip_indices:
            continue
        out_nodes.append(replacements.get(idx, n))
    return out_nodes, new_inits, fused_count


class MetaGraphCompiler:
    """Propagates static shapes on `torch.device('meta')` and emits pure-PyTorch `nn.Module`."""

    def __init__(
        self,
        model: onnx.ModelProto,
        batch_size: int = 1,
        default_hw: tuple[int, int] = (640, 640),
        output_override: list[str] | None = None,
        fuse_bn: bool = True,
    ) -> None:
        self.batch_size = batch_size
        self.default_hw = default_hw
        raw_inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
        nodes, target_outputs = extract_subgraph_nodes(model, output_override)
        self.fused_bn_count = 0
        if fuse_bn:
            nodes, raw_inits, self.fused_bn_count = fuse_conv_bn(nodes, raw_inits, set(target_outputs))
        self.nodes = nodes
        self.target_outputs = target_outputs
        self.initializers = raw_inits

        init_names = set(raw_inits.keys())
        referenced_inputs = {inp for n in self.nodes for inp in n.input if inp} | set(self.target_outputs)
        self.graph_inputs: list[tuple[str, list[int], str]] = []
        for inp in model.graph.input:
            if inp.name in init_names or inp.name not in referenced_inputs:
                continue
            t = inp.type.tensor_type
            dtype_name = onnx.TensorProto.DataType.Name(t.elem_type)
            dims = []
            for idx, d in enumerate(t.shape.dim):
                if d.dim_value > 0:
                    dims.append(int(d.dim_value))
                elif idx == 0:
                    dims.append(batch_size)
                elif idx == 2:
                    dims.append(default_hw[0])
                elif idx == 3:
                    dims.append(default_hw[1])
                else:
                    dims.append(1)
            if len(dims) == 4 and (not t.shape.dim[0].dim_value):
                dims[0] = batch_size
            self.graph_inputs.append((inp.name, dims, dtype_name))

        # Compile-time environment:
        # - `meta_env`: maps tensor name -> meta torch.Tensor (shape & dtype only, ZERO data!)
        # - `const_env`: maps tensor name -> small concrete numpy array ONLY for constants / shape metadata
        self.meta_env: dict[str, torch.Tensor] = {}
        self.const_env: dict[str, np.ndarray] = {}
        self.var_names: dict[str, str] = {}
        self.buffers: dict[str, torch.Tensor] = {}
        self.buffer_attr_map: dict[str, str] = {}
        self.code_lines: list[str] = []
        self.layer_records: list[dict[str, Any]] = []
        self.total_macs: int = 0
        self._used_idents: set[str] = set()

    def _unique_ident(self, raw: str, prefix: str) -> str:
        base = sanitize_ident(raw, prefix)
        cand = base
        k = 1
        while cand in self._used_idents:
            cand = f"{base}_{k}"
            k += 1
        self._used_idents.add(cand)
        return cand

    @staticmethod
    def _np_to_torch_dtype(arr: np.ndarray, fp16_weights: bool = True) -> torch.dtype:
        if arr.dtype in (np.float16, np.float32, np.float64):
            return torch.float16 if fp16_weights else torch.float32
        if arr.dtype in (np.int64, np.int32, np.int16, np.int8, np.uint8):
            return torch.int64
        if arr.dtype == np.bool_:
            return torch.bool
        return torch.float16 if fp16_weights else torch.float32

    def _ensure_buffer(self, onnx_name: str, arr: np.ndarray, force_1d: bool = False) -> str:
        key = f"{onnx_name}__1d" if force_1d else onnx_name
        if key in self.buffer_attr_map:
            return f"self.{self.buffer_attr_map[key]}"
        attr = self._unique_ident(key, "w")
        data = arr.reshape(-1) if force_1d else arr
        tdtype = self._np_to_torch_dtype(data, fp16_weights=True)
        if tdtype == torch.float16:
            t_cpu = torch.from_numpy(np.ascontiguousarray(data.astype(np.float16)))
        elif tdtype == torch.int64:
            t_cpu = torch.from_numpy(np.ascontiguousarray(data.astype(np.int64)))
        elif tdtype == torch.bool:
            t_cpu = torch.from_numpy(np.ascontiguousarray(data.astype(np.bool_)))
        else:
            t_cpu = torch.from_numpy(np.ascontiguousarray(data))
        self.buffers[attr] = t_cpu
        self.buffer_attr_map[key] = attr
        return f"self.{attr}"

    def _expr(self, name: str, require_tensor: bool = False) -> str:
        if name in self.var_names:
            return self.var_names[name]
        if name in self.const_env:
            arr = self.const_env[name]
            if arr.ndim == 0 and not require_tensor:
                val = arr.item()
                if isinstance(val, float):
                    return f"{val:.8g}"
                return repr(val)
            return self._ensure_buffer(name, arr)
        if name in self.initializers:
            return self._ensure_buffer(name, self.initializers[name])
        raise KeyError(f"Unknown tensor reference: {name}")

    def _meta(self, name: str) -> torch.Tensor:
        if name in self.meta_env:
            return self.meta_env[name]
        arr = self.const_env.get(name, self.initializers.get(name))
        if arr is None:
            raise KeyError(f"Missing meta tensor for {name}")
        tdtype = self._np_to_torch_dtype(arr, fp16_weights=True)
        t = torch.empty(tuple(arr.shape), dtype=tdtype, device="meta")
        self.meta_env[name] = t
        return t

    def _bind_out(self, onnx_out: str, meta_t: torch.Tensor, expr_rhs: str) -> None:
        self.meta_env[onnx_out] = meta_t
        v = self._unique_ident(onnx_out, "v")
        self.var_names[onnx_out] = v
        self.code_lines.append(f"        {v} = {expr_rhs}")

    def compile_meta(self) -> dict[str, Any]:
        # Seed initializers
        for name, arr in self.initializers.items():
            tdtype = self._np_to_torch_dtype(arr, fp16_weights=True)
            self.meta_env[name] = torch.empty(tuple(arr.shape), dtype=tdtype, device="meta")
            if arr.size <= 64 and arr.dtype.kind in ("i", "u", "b", "f"):
                self.const_env[name] = arr

        # Seed graph inputs (FP16 for float inputs on Spyre)
        input_arg_names: list[str] = []
        for idx, (name, dims, dtype_name) in enumerate(self.graph_inputs):
            arg = "x" if idx == 0 else self._unique_ident(name, "in")
            input_arg_names.append(arg)
            self.var_names[name] = arg
            tdtype = torch.float16 if "FLOAT" in dtype_name else torch.int64
            self.meta_env[name] = torch.empty(tuple(dims), dtype=tdtype, device="meta")

        # Walk nodes in topological order
        for idx, node in enumerate(self.nodes):
            op = node.op_type
            attrs = get_attrs(node)
            ins = list(node.input)
            outs = list(node.output)

            # 1. Constant node
            if op == "Constant":
                arr = numpy_helper.to_array(attrs["value"])
                out0 = outs[0]
                self.initializers[out0] = arr
                tdtype = self._np_to_torch_dtype(arr, fp16_weights=True)
                self.meta_env[out0] = torch.empty(tuple(arr.shape), dtype=tdtype, device="meta")
                if arr.size <= 128:
                    self.const_env[out0] = arr
                continue

            # 2. Shape operator -> folds directly to a compile-time int64 constant array!
            if op == "Shape":
                src_shape = np.array(list(self._meta(ins[0]).shape), dtype=np.int64)
                out0 = outs[0]
                self.const_env[out0] = src_shape
                self.meta_env[out0] = torch.empty(src_shape.shape, dtype=torch.int64, device="meta")
                continue

            # 3. Fold pure compile-time metadata / shape algebra if all inputs are in const_env
            if all((not x or x in self.const_env) for x in ins) and op in {
                "Gather", "Unsqueeze", "Concat", "Cast", "Slice", "Add", "Sub", "Mul", "Div",
                "Equal", "Where", "ConstantOfShape", "Reshape", "Expand", "Tile", "Range",
                "Greater", "Less", "And", "Not",
            }:
                folded = self._fold_const_op(op, ins, attrs)
                if folded is not None:
                    out0 = outs[0]
                    self.const_env[out0] = folded
                    tdtype = self._np_to_torch_dtype(folded, fp16_weights=True)
                    self.meta_env[out0] = torch.empty(folded.shape, dtype=tdtype, device="meta")
                    continue

            # 4. Emit static PyTorch operation & propagate on `meta` device
            macs = self._emit_node(idx, op, ins, outs, attrs)
            self.total_macs += macs
            in_shapes = [list(self._meta(x).shape) for x in ins if x]
            out_shapes = [list(self._meta(x).shape) for x in outs if x]
            self.layer_records.append({
                "index": idx,
                "op_type": op,
                "category": OP_CATEGORIES.get(op, "Tensor_View_Math"),
                "name": node.name or f"{op}_{idx}",
                "input_shapes": in_shapes,
                "output_shapes": out_shapes,
                "macs": macs,
            })

        return {
            "input_args": input_arg_names,
            "inputs": [
                {"name": n, "arg": a, "shape": d, "dtype": "float16"}
                for (n, d, _), a in zip(self.graph_inputs, input_arg_names)
            ],
            "outputs": [
                {"name": o, "var": self._expr(o), "shape": list(self._meta(o).shape), "dtype": str(self._meta(o).dtype)}
                for o in self.target_outputs
            ],
            "emitted_ops": len(self.layer_records),
            "fused_bn_count": self.fused_bn_count,
            "total_macs": self.total_macs,
            "total_gflops": round(2.0 * self.total_macs / 1e9, 4),
            "num_buffers": len(self.buffers),
            "weight_fp16_bytes": int(sum(t.numel() * t.element_size() for t in self.buffers.values())),
        }

    def _fold_const_op(self, op: str, ins: list[str], attrs: dict[str, Any]) -> np.ndarray | None:
        arrs = [self.const_env[x] if x else None for x in ins]
        try:
            if op == "Gather":
                axis = int(attrs.get("axis", 0))
                return np.take(arrs[0], arrs[1].astype(np.int64), axis=axis)
            if op == "Unsqueeze":
                axes = attrs.get("axes") if "axes" in attrs else arrs[1].reshape(-1).tolist()
                res = arrs[0]
                for ax in sorted(int(a) if int(a) >= 0 else int(a) + res.ndim + len(axes) for a in axes):
                    res = np.expand_dims(res, axis=ax)
                return res
            if op == "Concat":
                return np.concatenate(arrs, axis=int(attrs["axis"]))
            if op == "Cast":
                to = int(attrs["to"])
                if to in (onnx.TensorProto.INT64, onnx.TensorProto.INT32):
                    return arrs[0].astype(np.int64)
                if to == onnx.TensorProto.BOOL:
                    return arrs[0].astype(np.bool_)
                return arrs[0].astype(np.float32)
            if op == "ConstantOfShape":
                shape = tuple(int(v) for v in arrs[0].reshape(-1))
                if sum(shape) > 128 or np.prod(shape) > 128:
                    return None
                fill = numpy_helper.to_array(attrs["value"]).reshape(-1)[0] if "value" in attrs else np.float32(0.0)
                return np.full(shape, fill)
            if op == "Slice":
                data = arrs[0]
                starts = arrs[1].reshape(-1).astype(np.int64)
                ends = arrs[2].reshape(-1).astype(np.int64)
                axes = arrs[3].reshape(-1).astype(np.int64) if len(arrs) > 3 and arrs[3] is not None else np.arange(len(starts))
                steps = arrs[4].reshape(-1).astype(np.int64) if len(arrs) > 4 and arrs[4] is not None else np.ones(len(starts), dtype=np.int64)
                slices = [slice(None)] * data.ndim
                for s, e, ax, st in zip(starts, ends, axes, steps):
                    slices[int(ax)] = slice(None if s <= -9e17 else int(s), None if e >= 9e17 else int(e), int(st))
                return data[tuple(slices)]
            if op == "Add":
                return arrs[0] + arrs[1]
            if op == "Sub":
                return arrs[0] - arrs[1]
            if op == "Mul":
                return arrs[0] * arrs[1]
            if op == "Div":
                if arrs[0].dtype.kind in ("i", "u"):
                    return arrs[0] // arrs[1]
                return arrs[0] / arrs[1]
            if op == "Equal":
                return np.equal(arrs[0], arrs[1])
            if op == "Greater":
                return np.greater(arrs[0], arrs[1])
            if op == "Less":
                return np.less(arrs[0], arrs[1])
            if op == "And":
                return np.logical_and(arrs[0], arrs[1])
            if op == "Not":
                return np.logical_not(arrs[0])
            if op == "Where":
                return np.where(arrs[0].astype(bool), arrs[1], arrs[2])
            if op == "Reshape":
                return np.reshape(arrs[0], tuple(int(v) for v in arrs[1].reshape(-1)))
            if op == "Expand":
                out = np.broadcast_to(arrs[0], tuple(int(v) for v in arrs[1].reshape(-1))).copy()
                return out if out.size <= 128 else None
            if op == "Tile":
                out = np.tile(arrs[0], tuple(int(v) for v in arrs[1].reshape(-1)))
                return out if out.size <= 128 else None
            if op == "Range":
                out = np.arange(arrs[0].item(), arrs[1].item(), arrs[2].item())
                return out if out.size <= 128 else None
        except Exception:
            return None
        return None

    def _emit_node(self, idx: int, op: str, ins: list[str], outs: list[str], attrs: dict[str, Any]) -> int:
        macs = 0
        if op == "Conv":
            x_m, w_m = self._meta(ins[0]), self._meta(ins[1])
            b_m = self._meta(ins[2]) if len(ins) > 2 and ins[2] else None
            strides = tuple(int(v) for v in attrs.get("strides", [1, 1]))
            dilations = tuple(int(v) for v in attrs.get("dilations", [1, 1]))
            group = int(attrs.get("group", 1))
            pads = [int(v) for v in attrs.get("pads", [0, 0, 0, 0])]
            x_expr = self._expr(ins[0])
            w_expr = self._expr(ins[1])
            b_expr = self._expr(ins[2]) if b_m is not None else "None"
            if pads[0] == pads[2] and pads[1] == pads[3]:
                pad_tuple = (pads[0], pads[1])
                y_m = F.conv2d(x_m, w_m, b_m, stride=strides, padding=pad_tuple, dilation=dilations, groups=group)
                rhs = f"F.conv2d({x_expr}, {w_expr}, {b_expr}, stride={strides}, padding={pad_tuple}, dilation={dilations}, groups={group})"
            else:
                # Asymmetric padding: [top, left, bottom, right] -> F.pad expects (left, right, top, bottom)
                p4 = (pads[1], pads[3], pads[0], pads[2])
                xp_m = F.pad(x_m, p4)
                y_m = F.conv2d(xp_m, w_m, b_m, stride=strides, padding=0, dilation=dilations, groups=group)
                rhs = f"F.conv2d(F.pad({x_expr}, {p4}), {w_expr}, {b_expr}, stride={strides}, padding=0, dilation={dilations}, groups={group})"
            macs = int(y_m.shape[0] * y_m.shape[1] * y_m.shape[2] * y_m.shape[3] * (w_m.shape[1] * w_m.shape[2] * w_m.shape[3]))
            self._bind_out(outs[0], y_m, rhs)
            return macs

        if op == "BatchNormalization":
            x_m = self._meta(ins[0])
            eps = float(attrs.get("epsilon", 1e-5))
            if all(ins[i] in self.initializers for i in range(1, 5)):
                # Pre-compute affine scale & bias in FP64 offline to prevent FP16 running_var overflow (>65504)
                scale = self.initializers[ins[1]].astype(np.float64).reshape(-1)
                bias = self.initializers[ins[2]].astype(np.float64).reshape(-1)
                mean = self.initializers[ins[3]].astype(np.float64).reshape(-1)
                var = self.initializers[ins[4]].astype(np.float64).reshape(-1)
                c_dim = scale.size
                bcast_shape = [1, c_dim] + [1] * max(0, x_m.ndim - 2)
                scale_eff = (scale / np.sqrt(var + eps)).astype(np.float32).reshape(bcast_shape)
                bias_eff = (bias - mean * (scale / np.sqrt(var + eps))).astype(np.float32).reshape(bcast_shape)
                sc_e = self._ensure_buffer(f"{ins[1]}__bn_sc_{idx}", scale_eff)
                bi_e = self._ensure_buffer(f"{ins[2]}__bn_bi_{idx}", bias_eff)
                y_m = x_m * torch.empty(tuple(bcast_shape), dtype=x_m.dtype, device="meta")
                rhs = f"({self._expr(ins[0])} * {sc_e} + {bi_e})"
            else:
                s_m, b_m, m_m, v_m = (self._meta(ins[i]) for i in range(1, 5))
                y_m = F.batch_norm(x_m, m_m, v_m, s_m, b_m, training=False, eps=eps)
                rhs = f"F.batch_norm({self._expr(ins[0])}, {self._expr(ins[3])}, {self._expr(ins[4])}, {self._expr(ins[1])}, {self._expr(ins[2])}, False, 0.1, {eps})"
            self._bind_out(outs[0], y_m, rhs)
            return 0

        if op == "Gemm":
            a_m, b_m = self._meta(ins[0]), self._meta(ins[1])
            c_m = self._meta(ins[2]) if len(ins) > 2 and ins[2] else None
            trans_b = int(attrs.get("transB", 0))
            alpha = float(attrs.get("alpha", 1.0))
            beta = float(attrs.get("beta", 1.0))
            a_e, b_e = self._expr(ins[0]), self._expr(ins[1])
            if trans_b == 1 and alpha == 1.0 and beta == 1.0:
                y_m = F.linear(a_m, b_m, c_m)
                c_e = self._expr(ins[2]) if c_m is not None else "None"
                rhs = f"F.linear({a_e}, {b_e}, {c_e})"
                macs = int(np.prod(a_m.shape[:-1]) * a_m.shape[-1] * b_m.shape[0])
            else:
                bt_m = b_m.transpose(-1, -2) if trans_b else b_m
                y_m = torch.matmul(a_m, bt_m)
                bt_e = f"{b_e}.transpose(-1, -2)" if trans_b else b_e
                rhs = f"torch.matmul({a_e}, {bt_e})"
                if alpha != 1.0:
                    rhs = f"({rhs} * {alpha})"
                if c_m is not None:
                    c_e = self._expr(ins[2])
                    rhs = f"({rhs} + {c_e})" if beta == 1.0 else f"({rhs} + {beta} * {c_e})"
                macs = int(np.prod(a_m.shape[:-1]) * a_m.shape[-1] * bt_m.shape[-1])
            self._bind_out(outs[0], y_m, rhs)
            return macs

        if op == "MatMul":
            a_m, b_m = self._meta(ins[0]), self._meta(ins[1])
            if a_m.dtype != b_m.dtype:
                b_m = b_m.to(a_m.dtype)
            y_m = torch.matmul(a_m, b_m)
            macs = int(np.prod(y_m.shape) * a_m.shape[-1])
            a_e = self._expr(ins[0], require_tensor=True)
            # Spyre DeepRT natively supports F.linear (COMPILE_OK 0.67s), whereas 3D@2D or 4D@4D torch.matmul
            # triggers sengraphFoldingHelper !misMatch / stickify range_check. Lower to F.linear or 3D torch.bmm!
            if b_m.ndim == 2 and ins[1] in self.initializers and a_m.ndim >= 2:
                w_t = np.ascontiguousarray(self.initializers[ins[1]].T)
                wt_e = self._ensure_buffer(f"{ins[1]}__linT_{idx}", w_t)
                rhs = f"F.linear({a_e}, {wt_e})"
            elif a_m.ndim == 4 and b_m.ndim == 4 and a_m.shape[0] == b_m.shape[0] and a_m.shape[1] == b_m.shape[1]:
                bh = int(a_m.shape[0] * a_m.shape[1])
                m_dim, k_dim, n_dim = int(a_m.shape[2]), int(a_m.shape[3]), int(b_m.shape[3])
                out_4d = (int(a_m.shape[0]), int(a_m.shape[1]), m_dim, n_dim)
                b_e = self._expr(ins[1], require_tensor=True)
                rhs = (
                    f"torch.bmm({a_e}.reshape({(bh, m_dim, k_dim)}), "
                    f"{b_e}.reshape({(bh, k_dim, n_dim)})).reshape({out_4d})"
                )
            else:
                rhs = f"torch.matmul({a_e}, {self._expr(ins[1], require_tensor=True)})"
            self._bind_out(outs[0], y_m, rhs)
            return macs

        if op in ("LayerNormalization", "VsxLayerNorm"):
            x_m, w_m = self._meta(ins[0]), self._meta(ins[1])
            b_m = self._meta(ins[2]) if len(ins) > 2 and ins[2] else None
            eps = float(attrs.get("epsilon", 1e-5))
            norm_shape = tuple(int(v) for v in w_m.shape)
            y_m = F.layer_norm(x_m, norm_shape, w_m, b_m, eps=eps)
            b_e = self._expr(ins[2]) if b_m is not None else "None"
            self._bind_out(outs[0], y_m, f"F.layer_norm({self._expr(ins[0])}, {norm_shape}, {self._expr(ins[1])}, {b_e}, {eps})")
            return 0

        if op == "PRelu":
            # Spyre torch_sendnn / libflex segfaults on native `aten.prelu` (KeyError SenSuperNodeV2 / SIGSEGV).
            # Decompose algebraically: PRelu(x, w) == ReLU(x) - w * ReLU(-x), using only supported ReLU + Mul + Sub!
            x_m = self._meta(ins[0])
            x_e = self._expr(ins[0], require_tensor=True)
            if ins[1] in self.initializers:
                raw_w = self.initializers[ins[1]]
                c_dim = raw_w.size
                bcast_shape = [1, c_dim] + [1] * max(0, x_m.ndim - 2) if c_dim > 1 else [1]
                w_reshaped = np.ascontiguousarray(raw_w.reshape(bcast_shape))
                w_expr = self._ensure_buffer(f"{ins[1]}__prelu_bcast_{idx}", w_reshaped)
                w_m = torch.empty(tuple(bcast_shape), dtype=x_m.dtype, device="meta")
            else:
                w_m = self._meta(ins[1])
                w_expr = self._expr(ins[1], require_tensor=True)
            y_m = F.relu(x_m) - w_m * F.relu(-x_m)
            self._bind_out(outs[0], y_m, f"(F.relu({x_e}) - {w_expr} * F.relu(-{x_e}))")
            return 0

        if op == "Relu":
            x_m = self._meta(ins[0])
            self._bind_out(outs[0], F.relu(x_m), f"F.relu({self._expr(ins[0])})")
            return 0

        if op == "Sigmoid":
            x_m = self._meta(ins[0])
            self._bind_out(outs[0], torch.sigmoid(x_m), f"torch.sigmoid({self._expr(ins[0])})")
            return 0

        if op == "Softmax":
            x_m = self._meta(ins[0])
            axis = int(attrs.get("axis", -1))
            self._bind_out(outs[0], F.softmax(x_m, dim=axis), f"F.softmax({self._expr(ins[0])}, dim={axis})")
            return 0

        if op == "Erf":
            x_m = self._meta(ins[0])
            self._bind_out(outs[0], torch.erf(x_m), f"torch.erf({self._expr(ins[0])})")
            return 0

        if op in ("Sin", "Cos", "Exp", "Log", "Sqrt", "Not", "Identity"):
            x_m = self._meta(ins[0])
            fn_map = {
                "Sin": ("torch.sin", torch.sin),
                "Cos": ("torch.cos", torch.cos),
                "Exp": ("torch.exp", torch.exp),
                "Log": ("torch.log", torch.log),
                "Sqrt": ("torch.sqrt", torch.sqrt),
                "Not": ("torch.logical_not", torch.logical_not),
                "Identity": ("", lambda t: t),
            }
            fn_name, fn = fn_map[op]
            y_m = fn(x_m)
            rhs = self._expr(ins[0]) if not fn_name else f"{fn_name}({self._expr(ins[0])})"
            self._bind_out(outs[0], y_m, rhs)
            return 0

        if op == "Clip":
            x_m = self._meta(ins[0])
            lo = float(self.const_env[ins[1]].reshape(-1)[0]) if len(ins) > 1 and ins[1] else None
            hi = float(self.const_env[ins[2]].reshape(-1)[0]) if len(ins) > 2 and ins[2] else None
            y_m = torch.clamp(x_m, min=lo, max=hi)
            self._bind_out(outs[0], y_m, f"torch.clamp({self._expr(ins[0])}, min={lo!r}, max={hi!r})")
            return 0

        if op in ("Add", "Sub", "Mul", "Div", "Pow", "Equal", "Greater", "Less", "And"):
            a_m, b_m = self._meta(ins[0]), self._meta(ins[1])
            a_e, b_e = self._expr(ins[0]), self._expr(ins[1])
            if op == "Add":
                y_m, rhs = a_m + b_m, f"({a_e} + {b_e})"
            elif op == "Sub":
                y_m, rhs = a_m - b_m, f"({a_e} - {b_e})"
            elif op == "Mul":
                y_m, rhs = a_m * b_m, f"({a_e} * {b_e})"
            elif op == "Div":
                if a_m.dtype == torch.int64 and b_m.dtype == torch.int64:
                    y_m, rhs = torch.div(a_m, b_m, rounding_mode="trunc"), f"torch.div({a_e}, {b_e}, rounding_mode='trunc')"
                else:
                    y_m, rhs = a_m / b_m, f"({a_e} / {b_e})"
            elif op == "Pow":
                y_m, rhs = torch.pow(a_m, b_m), f"torch.pow({a_e}, {b_e})"
            elif op == "Equal":
                y_m, rhs = torch.eq(a_m, b_m), f"torch.eq({a_e}, {b_e})"
            elif op == "Greater":
                y_m, rhs = torch.gt(a_m, b_m), f"torch.gt({a_e}, {b_e})"
            elif op == "Less":
                y_m, rhs = torch.lt(a_m, b_m), f"torch.lt({a_e}, {b_e})"
            else:
                y_m, rhs = torch.logical_and(a_m, b_m), f"torch.logical_and({a_e}, {b_e})"
            self._bind_out(outs[0], y_m, rhs)
            return 0

        if op == "Where":
            c_m, x_m, y_in_m = self._meta(ins[0]).to(torch.bool), self._meta(ins[1]), self._meta(ins[2])
            if x_m.dtype != y_in_m.dtype and torch.float16 in (x_m.dtype, y_in_m.dtype):
                x_m, y_in_m = x_m.to(torch.float16), y_in_m.to(torch.float16)
            y_m = torch.where(c_m, x_m, y_in_m)
            self._bind_out(outs[0], y_m, f"torch.where({self._expr(ins[0])}, {self._expr(ins[1])}, {self._expr(ins[2])})")
            return 0

        if op in ("MaxPool", "AveragePool"):
            x_m = self._meta(ins[0])
            ks = tuple(int(v) for v in attrs["kernel_shape"])
            strides = tuple(int(v) for v in attrs.get("strides", ks))
            ceil_mode = bool(attrs.get("ceil_mode", 0))
            pads = [int(v) for v in attrs.get("pads", [0, 0, 0, 0])]
            x_e = self._expr(ins[0])
            if pads[0] == pads[2] and pads[1] == pads[3]:
                pt = (pads[0], pads[1])
                if op == "MaxPool":
                    dil = tuple(int(v) for v in attrs.get("dilations", [1, 1]))
                    y_m = F.max_pool2d(x_m, kernel_size=ks, stride=strides, padding=pt, dilation=dil, ceil_mode=ceil_mode)
                    rhs = f"F.max_pool2d({x_e}, kernel_size={ks}, stride={strides}, padding={pt}, dilation={dil}, ceil_mode={ceil_mode})"
                else:
                    cip = bool(attrs.get("count_include_pad", 0))
                    y_m = F.avg_pool2d(x_m, kernel_size=ks, stride=strides, padding=pt, ceil_mode=ceil_mode, count_include_pad=cip)
                    rhs = f"F.avg_pool2d({x_e}, kernel_size={ks}, stride={strides}, padding={pt}, ceil_mode={ceil_mode}, count_include_pad={cip})"
            else:
                p4 = (pads[1], pads[3], pads[0], pads[2])
                fill = float("-inf") if op == "MaxPool" else 0.0
                xp_m = F.pad(x_m, p4, value=fill)
                if op == "MaxPool":
                    y_m = F.max_pool2d(xp_m, kernel_size=ks, stride=strides, padding=0, ceil_mode=ceil_mode)
                    rhs = f"F.max_pool2d(F.pad({x_e}, {p4}, value=float('-inf')), kernel_size={ks}, stride={strides}, padding=0, ceil_mode={ceil_mode})"
                else:
                    y_m = F.avg_pool2d(xp_m, kernel_size=ks, stride=strides, padding=0, ceil_mode=ceil_mode)
                    rhs = f"F.avg_pool2d(F.pad({x_e}, {p4}), kernel_size={ks}, stride={strides}, padding=0, ceil_mode={ceil_mode})"
            self._bind_out(outs[0], y_m, rhs)
            return 0

        if op == "Resize":
            x_m = self._meta(ins[0])
            mode = str(attrs.get("mode", "nearest"))
            pt_mode = "bilinear" if mode == "linear" else mode
            if len(ins) > 3 and ins[3] and ins[3] in self.const_env and self.const_env[ins[3]].size >= 4:
                sz = self.const_env[ins[3]].reshape(-1)
                target_hw = (int(sz[-2]), int(sz[-1]))
            else:
                sc = self.const_env[ins[2]].reshape(-1)
                target_hw = (int(round(x_m.shape[-2] * float(sc[-2]))), int(round(x_m.shape[-1] * float(sc[-1]))))
            align = False if pt_mode in ("bilinear", "bicubic") else None
            in_h, in_w = int(x_m.shape[-2]), int(x_m.shape[-1])
            # torch_sendnn's upsample converter indexes `scale_factors[0]`, so pass explicit `scale_factor=(sh, sw)`!
            if in_h > 0 and in_w > 0:
                scale_hw = (round(target_hw[0] / in_h, 6), round(target_hw[1] / in_w, 6))
                y_m = F.interpolate(x_m, scale_factor=scale_hw, mode=pt_mode, align_corners=align)
                rhs = f"F.interpolate({self._expr(ins[0])}, scale_factor={scale_hw}, mode={pt_mode!r}, align_corners={align!r})"
            else:
                y_m = F.interpolate(x_m, size=target_hw, mode=pt_mode, align_corners=align)
                rhs = f"F.interpolate({self._expr(ins[0])}, size={target_hw}, mode={pt_mode!r}, align_corners={align!r})"
            self._bind_out(outs[0], y_m, rhs)
            return 0

        if op == "GridSample":
            x_m, g_m = self._meta(ins[0]), self._meta(ins[1])
            mode = str(attrs.get("mode", "bilinear"))
            pad_mode = str(attrs.get("padding_mode", "zeros"))
            align = bool(attrs.get("align_corners", 0))
            y_m = F.grid_sample(x_m, g_m.to(x_m.dtype), mode=mode, padding_mode=pad_mode, align_corners=align)
            rhs = f"F.grid_sample({self._expr(ins[0])}, {self._expr(ins[1])}, mode={mode!r}, padding_mode={pad_mode!r}, align_corners={align!r})"
            self._bind_out(outs[0], y_m, rhs)
            return 0

        if op == "Flatten":
            x_m = self._meta(ins[0])
            axis = int(attrs.get("axis", 1))
            y_m = torch.flatten(x_m, start_dim=axis) if axis > 0 else x_m.reshape(1, -1)
            rhs = f"torch.flatten({self._expr(ins[0])}, start_dim={axis})" if axis > 0 else f"{self._expr(ins[0])}.reshape(1, -1)"
            self._bind_out(outs[0], y_m, rhs)
            return 0

        if op == "Reshape":
            x_m = self._meta(ins[0])
            raw_shape = [int(v) for v in self.const_env[ins[1]].reshape(-1)]
            allowzero = int(attrs.get("allowzero", 0))
            resolved = [int(x_m.shape[i]) if (v == 0 and not allowzero) else v for i, v in enumerate(raw_shape)]
            y_m = x_m.reshape(tuple(resolved))
            # Confirm concrete positive shape tuple so Spyre compiler sees static dims
            concrete = tuple(int(v) for v in y_m.shape)
            self._bind_out(outs[0], y_m, f"{self._expr(ins[0])}.reshape({concrete})")
            return 0

        if op == "Transpose":
            x_m = self._meta(ins[0])
            perm = tuple(int(v) for v in attrs["perm"])
            self._bind_out(outs[0], x_m.permute(perm), f"{self._expr(ins[0])}.permute({perm})")
            return 0

        if op == "Concat":
            axis = int(attrs["axis"])
            ms = [self._meta(x) for x in ins]
            target_dtype = torch.float16 if any(t.dtype == torch.float16 for t in ms) else ms[0].dtype
            ms = [t.to(target_dtype) for t in ms]
            y_m = torch.cat(ms, dim=axis)
            exprs = ", ".join(self._expr(x) for x in ins)
            self._bind_out(outs[0], y_m, f"torch.cat([{exprs}], dim={axis})")
            return 0

        if op == "Split":
            x_m = self._meta(ins[0])
            axis = int(attrs.get("axis", 0))
            if len(ins) > 1 and ins[1] and ins[1] in self.const_env:
                splits = [int(v) for v in self.const_env[ins[1]].reshape(-1)]
            elif "split" in attrs:
                splits = [int(v) for v in attrs["split"]]
            else:
                n = len(outs)
                dim_sz = int(x_m.shape[axis])
                splits = [dim_sz // n] * n
            parts_m = torch.split(x_m, splits, dim=axis)
            tmp = self._unique_ident(f"split_{idx}", "sp")
            self.code_lines.append(f"        {tmp} = torch.split({self._expr(ins[0])}, {splits}, dim={axis})")
            for k, out_name in enumerate(outs):
                if out_name:
                    self._bind_out(out_name, parts_m[k], f"{tmp}[{k}]")
            return 0

        if op == "Slice":
            x_m = self._meta(ins[0])
            starts = self.const_env[ins[1]].reshape(-1).astype(np.int64)
            ends = self.const_env[ins[2]].reshape(-1).astype(np.int64)
            axes = self.const_env[ins[3]].reshape(-1).astype(np.int64) if len(ins) > 3 and ins[3] else np.arange(len(starts))
            steps = self.const_env[ins[4]].reshape(-1).astype(np.int64) if len(ins) > 4 and ins[4] else np.ones(len(starts), dtype=np.int64)
            py_slices: list[slice] = [slice(None)] * x_m.ndim
            slice_strs = [":"] * x_m.ndim
            for s, e, ax, st in zip(starts, ends, axes, steps):
                ax_i = int(ax) if int(ax) >= 0 else int(ax) + x_m.ndim
                dim_len = int(x_m.shape[ax_i])
                s_v = None if s <= -dim_len * 4 else int(s)
                e_v = None if e >= dim_len * 4 else int(e)
                st_v = int(st)
                py_slices[ax_i] = slice(s_v, e_v, st_v)
                s_s = "" if s_v is None else str(s_v)
                e_s = "" if e_v is None else str(e_v)
                slice_strs[ax_i] = f"{s_s}:{e_s}" if st_v == 1 else f"{s_s}:{e_s}:{st_v}"
            y_m = x_m[tuple(py_slices)]
            self._bind_out(outs[0], y_m, f"{self._expr(ins[0])}[{', '.join(slice_strs)}]")
            return 0

        if op == "Unsqueeze":
            x_m = self._meta(ins[0])
            axes = attrs["axes"] if "axes" in attrs else self.const_env[ins[1]].reshape(-1).tolist()
            axes_norm = sorted(int(a) if int(a) >= 0 else int(a) + x_m.ndim + len(axes) for a in axes)
            y_m = x_m
            expr = self._expr(ins[0])
            for ax in axes_norm:
                y_m = y_m.unsqueeze(ax)
                expr = f"{expr}.unsqueeze({ax})"
            self._bind_out(outs[0], y_m, expr)
            return 0

        if op == "Expand":
            x_m = self._meta(ins[0])
            raw_sz = [int(v) for v in self.const_env[ins[1]].reshape(-1)]
            pad_ndim = max(x_m.ndim, len(raw_sz))
            x_dims = [1] * (pad_ndim - x_m.ndim) + list(x_m.shape)
            s_dims = [1] * (pad_ndim - len(raw_sz)) + raw_sz
            final_sz = tuple(max(int(a), int(b)) for a, b in zip(x_dims, s_dims))
            self._bind_out(outs[0], x_m.expand(final_sz), f"{self._expr(ins[0])}.expand({final_sz})")
            return 0

        if op == "Tile":
            x_m = self._meta(ins[0])
            reps = tuple(int(v) for v in self.const_env[ins[1]].reshape(-1))
            self._bind_out(outs[0], x_m.repeat(reps), f"{self._expr(ins[0])}.repeat({reps})")
            return 0

        if op == "Cast":
            x_m = self._meta(ins[0])
            to = int(attrs["to"])
            if to in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE):
                td, dt_str = torch.float16, "torch.float16"
            elif to == onnx.TensorProto.BOOL:
                td, dt_str = torch.bool, "torch.bool"
            else:
                td, dt_str = torch.int64, "torch.int64"
            self._bind_out(outs[0], x_m.to(td), f"{self._expr(ins[0])}.to({dt_str})")
            return 0

        if op in ("ReduceMean", "ReduceMax", "ReduceSum"):
            x_m = self._meta(ins[0])
            keepdim = bool(attrs.get("keepdims", 1))
            if "axes" in attrs:
                axes = tuple(int(v) for v in attrs["axes"])
            elif len(ins) > 1 and ins[1] and ins[1] in self.const_env:
                axes = tuple(int(v) for v in self.const_env[ins[1]].reshape(-1))
            else:
                axes = tuple(range(x_m.ndim))
            x_e = self._expr(ins[0])
            if op == "ReduceMean":
                y_m = torch.mean(x_m, dim=axes, keepdim=keepdim)
                rhs = f"torch.mean({x_e}, dim={axes}, keepdim={keepdim})"
            elif op == "ReduceSum":
                y_m = torch.sum(x_m, dim=axes, keepdim=keepdim)
                rhs = f"torch.sum({x_e}, dim={axes}, keepdim={keepdim})"
            else:
                ax0 = axes[0] if len(axes) == 1 else axes
                y_m = torch.amax(x_m, dim=ax0, keepdim=keepdim)
                rhs = f"torch.amax({x_e}, dim={ax0}, keepdim={keepdim})"
            self._bind_out(outs[0], y_m, rhs)
            return 0

        if op == "TopK":
            x_m = self._meta(ins[0])
            k_val = int(self.const_env[ins[1]].reshape(-1)[0])
            axis = int(attrs.get("axis", -1))
            largest = bool(attrs.get("largest", 1))
            sorted_flag = bool(attrs.get("sorted", 1))
            vals_m, idx_m = torch.topk(x_m, k=k_val, dim=axis, largest=largest, sorted=sorted_flag)
            tmp = self._unique_ident(f"topk_{idx}", "tk")
            self.code_lines.append(
                f"        {tmp} = torch.topk({self._expr(ins[0])}, k={k_val}, dim={axis}, largest={largest}, sorted={sorted_flag})"
            )
            if outs[0]:
                self._bind_out(outs[0], vals_m, f"{tmp}.values")
            if len(outs) > 1 and outs[1]:
                self._bind_out(outs[1], idx_m, f"{tmp}.indices")
            return 0

        if op == "Gather":
            x_m = self._meta(ins[0])
            axis = int(attrs.get("axis", 0))
            axis_norm = axis if axis >= 0 else axis + x_m.ndim
            if ins[1] in self.const_env and self.const_env[ins[1]].ndim == 0:
                idx_scalar = int(self.const_env[ins[1]].item())
                y_m = torch.select(x_m, dim=axis_norm, index=idx_scalar)
                rhs = f"torch.select({self._expr(ins[0])}, dim={axis_norm}, index={idx_scalar})"
            else:
                idx_m = self._meta(ins[1]).to(torch.int64)
                # General ONNX Gather via index_select + reshape
                flat_m = idx_m.reshape(-1)
                sel_m = torch.index_select(x_m, dim=axis_norm, index=flat_m)
                new_shape = tuple(list(x_m.shape[:axis_norm]) + list(idx_m.shape) + list(x_m.shape[axis_norm + 1:]))
                y_m = sel_m.reshape(new_shape)
                rhs = f"torch.index_select({self._expr(ins[0])}, dim={axis_norm}, index={self._expr(ins[1])}.reshape(-1)).reshape({new_shape})"
            self._bind_out(outs[0], y_m, rhs)
            return 0

        if op == "GatherElements":
            x_m = self._meta(ins[0])
            idx_m = self._meta(ins[1]).to(torch.int64)
            axis = int(attrs.get("axis", 0))
            y_m = torch.gather(x_m, dim=axis, index=idx_m)
            self._bind_out(outs[0], y_m, f"torch.gather({self._expr(ins[0])}, dim={axis}, index={self._expr(ins[1])})")
            return 0

        if op == "ConstantOfShape":
            shape = tuple(int(v) for v in self.const_env[ins[0]].reshape(-1))
            fill_arr = numpy_helper.to_array(attrs["value"]).reshape(-1) if "value" in attrs else np.array([0.0], dtype=np.float32)
            fill_val = fill_arr[0].item()
            td = self._np_to_torch_dtype(fill_arr, fp16_weights=True)
            dt_str = {torch.float16: "torch.float16", torch.int64: "torch.int64", torch.bool: "torch.bool"}[td]
            y_m = torch.full(shape, fill_val, dtype=td, device="meta")
            self._bind_out(outs[0], y_m, f"torch.full({shape}, {fill_val!r}, dtype={dt_str}, device=x.device)")
            return 0

        raise NotImplementedError(f"Unsupported ONNX op in static exporter: {op} (node #{idx} {ins} -> {outs})")

    def emit_python_source(self, class_name: str, slug: str, meta_summary: dict[str, Any]) -> str:
        args_sig = ", ".join(meta_summary["input_args"])
        ret_vars = ", ".join(o["var"] for o in meta_summary["outputs"])
        if len(meta_summary["outputs"]) == 1:
            ret_stmt = f"        return {ret_vars}"
        else:
            ret_stmt = f"        return ({ret_vars})"

        buf_lines: list[str] = []
        for attr, t in self.buffers.items():
            if t.dtype == torch.float16:
                buf_lines.append(f"        self.register_buffer('{attr}', torch.full({tuple(t.shape)}, 0.01, dtype=torch.float16))")
            elif t.dtype == torch.int64:
                buf_lines.append(f"        self.register_buffer('{attr}', torch.zeros({tuple(t.shape)}, dtype=torch.int64))")
            else:
                buf_lines.append(f"        self.register_buffer('{attr}', torch.zeros({tuple(t.shape)}, dtype=torch.bool))")

        header = [
            "#!/usr/bin/env python3",
            f'"""Auto-generated zero-dependency PyTorch FP16 static graph for IBM Spyre: {slug}."""',
            "from __future__ import annotations",
            "from pathlib import Path",
            "import torch",
            "import torch.nn as nn",
            "import torch.nn.functional as F",
            "",
            f"MODEL_SLUG = {slug!r}",
            f"INPUT_SPECS = {meta_summary['inputs']!r}",
            f"OUTPUT_SPECS = {meta_summary['outputs']!r}",
            "",
            "",
            f"class {class_name}(nn.Module):",
            "    def __init__(self) -> None:",
            "        super().__init__()",
            *(buf_lines or ["        pass"]),
            "",
            f"    def forward(self, {args_sig}):",
            *self.code_lines,
            ret_stmt,
            "",
            "",
            f"def load_model(weights_path: str | Path | None = None, device: str = 'cpu') -> {class_name}:",
            "    with torch.device(device):",
            f"        model = {class_name}()",
            "    model.eval()",
            "    if weights_path is not None and device != 'meta' and Path(weights_path).is_file():",
            "        state = torch.load(str(weights_path), map_location=device, weights_only=True)",
            "        model.load_state_dict(state, strict=True)",
            "    return model",
            "",
        ]
        return "\n".join(header)


def audit_single_onnx(onnx_path: Path, root_dir: Path) -> dict[str, Any]:
    """Static inspection of an ONNX file without executing any inference."""
    rel = str(onnx_path.relative_to(root_dir))
    model = onnx.load(str(onnx_path), load_external_data=False)
    inits = {i.name: i for i in model.graph.initializer}
    init_names = set(inits.keys())

    param_elements = 0
    raw_weight_bytes = 0
    for i in model.graph.initializer:
        arr = numpy_helper.to_array(i)
        param_elements += int(arr.size)
        raw_weight_bytes += int(arr.nbytes)

    inputs = []
    for inp in model.graph.input:
        if inp.name in init_names:
            continue
        t = inp.type.tensor_type
        inputs.append({
            "name": inp.name,
            "dtype": onnx.TensorProto.DataType.Name(t.elem_type),
            "shape": [d.dim_value if d.dim_value > 0 else (d.dim_param or "?") for d in t.shape.dim],
        })

    outputs = []
    for out in model.graph.output:
        t = out.type.tensor_type
        outputs.append({
            "name": out.name,
            "dtype": onnx.TensorProto.DataType.Name(t.elem_type),
            "shape": [d.dim_value if d.dim_value > 0 else (d.dim_param or "?") for d in t.shape.dim],
        })

    op_counts = Counter(n.op_type for n in model.graph.node)
    cat_counts: Counter[str] = Counter()
    for op, cnt in op_counts.items():
        cat_counts[OP_CATEGORIES.get(op, "Tensor_View_Math")] += cnt

    must_cut = sorted(op for op in op_counts if op in SPYRE_MUST_CUT_OPS)
    probe_ops = sorted(op for op in op_counts if op in SPYRE_PROBE_VERIFY_OPS)

    if must_cut:
        readiness = "CUT_REQUIRED"
    elif probe_ops:
        readiness = "PROBE_TRANSFORMER_OPS"
    elif rel == "face/faces.onnx":
        readiness = "CUT_YOLO_DETECT_TAIL"
    else:
        readiness = "READY_STATIC_FP16"

    fp16_mb = round(param_elements * 2 / (1024 * 1024), 2)
    return {
        "model_relpath": rel,
        "file_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(onnx_path),
        "opsets": { (x.domain or "ai.onnx"): int(x.version) for x in model.opset_import },
        "total_nodes": len(model.graph.node),
        "param_millions": round(param_elements / 1e6, 3),
        "weight_raw_mb": round(raw_weight_bytes / (1024 * 1024), 2),
        "weight_fp16_est_mb": fp16_mb,
        "fits_spyre_64mb_l3_scratchpad": fp16_mb <= 64.0,
        "inputs": inputs,
        "outputs": outputs,
        "op_histogram": dict(sorted(op_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "category_histogram": dict(sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "spyre_must_cut_ops": must_cut,
        "spyre_probe_verify_ops": probe_ops,
        "spyre_readiness": readiness,
    }


# Canonical target specifications for the Spyre Compile Kit
TARGET_SPECS: list[dict[str, Any]] = [
    {
        "slug": "aroface_webface12m",
        "class_name": "SpyreArofaceWebFace12M",
        "group": "Face Recognition (Aroface)",
        "onnx_rel": "face/aroface_adaface_webface12m.onnx",
        "default_hw": (112, 112),
        "output_override": None,
        "batches_to_verify": [1, 4, 8, 16],
        "note": "Full ResNet100/IR101 ArcFace/AdaFace embedding [B, 512]; 50 BatchNorm layers pre-fused into Conv.",
    },
    {
        "slug": "faces_yolov5_spyre_cut",
        "class_name": "SpyreYolov5FaceCut",
        "group": "Face Detection (YOLOv5-face)",
        "onnx_rel": "face/faces.onnx",
        "default_hw": (640, 640),
        "output_override": [
            "/model.23/m.0/Conv_output_0",
            "/model.23/m.1/Conv_output_0",
            "/model.23/m.2/Conv_output_0",
        ],
        "batches_to_verify": [1, 4, 8],
        "note": "Partitioned after 3 Detect Conv 1x1 heads (80x80, 40x40, 20x20); dynamic coordinate decode & NMS kept on CPU.",
    },
    {
        "slug": "scrfd_10g_spyre_cut",
        "class_name": "SpyreScrfd10GCut",
        "group": "Face Detection (SCRFD-10G + 5 Landmarks)",
        "onnx_rel": "face/scrfd_10g_bnkps_batch_nms.onnx",
        "default_hw": (640, 640),
        "output_override": ["441", "443", "444", "464", "466", "467", "487", "489", "490"],
        "batches_to_verify": [1, 4, 8],
        "note": "Partitioned before embedded postprocess/NonMaxSuppression; outputs 9 static cls/reg/kps Conv heads across strides 8/16/32.",
    },
    {
        "slug": "person_face_640",
        "class_name": "SpyrePersonFace640",
        "group": "Person + Face Joint Detection",
        "onnx_rel": "person/person_face_640.onnx",
        "default_hw": (640, 640),
        "output_override": None,
        "batches_to_verify": [1, 4, 8],
        "note": "Full 188-node static joint detector (9 SCRFD face heads + 3 YOLOv8 person heads); 0 dynamic NMS ops.",
    },
    {
        "slug": "rtdetrv2_r18_base_encoder",
        "class_name": "SpyreRtDetrV2R18Encoder",
        "group": "RT-DETR Base (COCO 80-cls: Traffic & Person) - Static Encoder Cut",
        "onnx_rel": "person/rtdetrv2-r18-120e.onnx",
        "default_hw": (640, 640),
        "output_override": [
            "/model/decoder/enc_output/norm/Add_1_output_0",
            "/model/decoder/enc_score_head/Add_output_0",
            "/model/decoder/Add_output_0",
        ],
        "batches_to_verify": [1],
        "note": "100% static ResNet18vd Backbone + HybridEncoder (AIFI Transformer + CCFPN) + Encoder Score/BBox heads (cut right before TopK & GridSample).",
    },
    {
        "slug": "rtdetrv2_r18_base_full",
        "class_name": "SpyreRtDetrV2R18Full",
        "group": "RT-DETR Base (COCO 80-cls: Traffic & Person) - Full Graph Probe",
        "onnx_rel": "person/rtdetrv2-r18-120e.onnx",
        "default_hw": (640, 640),
        "output_override": None,
        "batches_to_verify": [1],
        "note": "Full RT-DETRv2-R18 including TopK query selection & 9 MSDeformAttn GridSample ops (shape-folded to test full Spyre compiler support).",
    },
    {
        "slug": "yolo11m_traffic",
        "class_name": "SpyreYolo11mTraffic",
        "group": "Traffic Detection (YOLO11m 4-cls)",
        "onnx_rel": "traffic/yolo11m_traffic.onnx",
        "default_hw": (640, 640),
        "output_override": None,
        "batches_to_verify": [1, 4, 8],
        "note": "Full 403-node YOLO11m with C2PSA Self-Attention block -> static output [B, 8, 8400] before CPU NMS.",
    },
    {
        "slug": "rfdetr_medium_traffic_encoder",
        "class_name": "SpyreRfDetrMediumEncoder",
        "group": "Traffic Detection (RF-DETR Medium 576) - Static ViT+Projector Cut",
        "onnx_rel": "traffic/rfdetr_medium_traffic_576.onnx",
        "default_hw": (576, 576),
        "output_override": [
            "/transformer/enc_output_norm.0/LayerNormalization_output_0",
            "/transformer/enc_out_class_embed.0/Add_output_0",
        ],
        "batches_to_verify": [1],
        "note": "100% static DINOv2 ViT-12 Global-Attention Backbone + Multi-scale Projector + Encoder Projection (>90% of total FLOPs, cut before TopK/GridSample).",
    },
    {
        "slug": "rfdetr_medium_traffic_full",
        "class_name": "SpyreRfDetrMediumFull",
        "group": "Traffic Detection (RF-DETR Medium 576) - Full Graph Probe",
        "onnx_rel": "traffic/rfdetr_medium_traffic_576.onnx",
        "default_hw": (576, 576),
        "output_override": None,
        "batches_to_verify": [1],
        "note": "Full RF-DETR Medium 576 (shape-folded) to probe TopK + GatherElements + 4 GridSample ops on Spyre sendnn.",
    },
]


def verify_generated_module_on_meta(py_path: Path, batch_sizes: list[int]) -> dict[str, Any]:
    """Verify generated `model.py` ONLY on `torch.device('meta')` + `torch.fx` (NO data execution!)."""
    spec = importlib.util.spec_from_file_location(py_path.stem, str(py_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    model = mod.load_model(weights_path=None, device="meta")
    in_shape = list(mod.INPUT_SPECS[0]["shape"])

    supported_batches: list[int] = []
    batch_errors: dict[int, str] = {}
    meta_out_shapes_b1: list[list[int]] = []

    for b in batch_sizes:
        try:
            test_shape = [b] + in_shape[1:]
            x_meta = torch.empty(tuple(test_shape), dtype=torch.float16, device="meta")
            outs = model(x_meta)
            out_tuple = outs if isinstance(outs, tuple) else (outs,)
            if b == 1:
                meta_out_shapes_b1 = [list(t.shape) for t in out_tuple]
            supported_batches.append(b)
        except Exception as exc:
            batch_errors[b] = str(exc)

    # Symbolic FX trace check (zero data execution!)
    fx_nodes = 0
    fx_ops: dict[str, int] = {}
    fx_traceable = False
    try:
        gm = torch.fx.symbolic_trace(model)
        fx_traceable = True
        fx_counter: Counter[str] = Counter()
        for n in gm.graph.nodes:
            if n.op in ("call_function", "call_method", "call_module"):
                fx_nodes += 1
                target_name = n.target if isinstance(n.target, str) else getattr(n.target, "__name__", str(n.target))
                fx_counter[target_name] += 1
        fx_ops = dict(sorted(fx_counter.items(), key=lambda kv: (-kv[1], kv[0])))
    except Exception as exc:
        batch_errors[-1] = f"fx_symbolic_trace: {exc}"

    return {
        "meta_verified": 1 in supported_batches,
        "supported_static_batches_in_b1_graph": supported_batches,
        "meta_output_shapes_b1": meta_out_shapes_b1,
        "fx_symbolic_traceable": fx_traceable,
        "fx_call_nodes": fx_nodes,
        "fx_op_histogram": fx_ops,
        "notes": batch_errors,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx-root", default="/home/doanh/onnx_models", help="Directory containing source ONNX models")
    ap.add_argument("--audit-out", default="reports/spyre_layer_audit.json", help="Output JSON for full layer audit")
    ap.add_argument("--kit-dir", default="dist/spyre_compile_kit", help="Output directory for portable Spyre compile kit")
    args = ap.parse_args()

    onnx_root = Path(args.onnx_root).resolve()
    kit_dir = Path(args.kit_dir).resolve()
    models_out_dir = kit_dir / "models"
    models_out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Static audit of ALL ONNX models in onnx_root
    all_onnx = sorted(onnx_root.rglob("*.onnx"))
    print(f"[1/2] Auditing {len(all_onnx)} ONNX models in {onnx_root} (static protobuf inspection only)...")
    audit_results = [audit_single_onnx(p, onnx_root) for p in all_onnx]

    # 2. Export & meta-verify canonical target Spyre models
    print(f"[2/2] Generating offline pure-PyTorch FP16 Spyre compile modules into {models_out_dir}...")
    exported_manifests: list[dict[str, Any]] = []

    for spec in TARGET_SPECS:
        onnx_path = onnx_root / spec["onnx_rel"]
        if not onnx_path.exists():
            print(f"  [SKIP] Missing {onnx_path}")
            continue
        slug = spec["slug"]
        print(f"  -> Compiling static graph `{slug}` from {spec['onnx_rel']}...")
        onnx_model = onnx.load(str(onnx_path))
        compiler = MetaGraphCompiler(
            onnx_model,
            batch_size=1,
            default_hw=spec["default_hw"],
            output_override=spec["output_override"],
            fuse_bn=True,
        )
        meta_summary = compiler.compile_meta()
        py_src = compiler.emit_python_source(spec["class_name"], slug, meta_summary)

        target_dir = models_out_dir / slug
        target_dir.mkdir(parents=True, exist_ok=True)
        py_file = target_dir / "model.py"
        pt_file = target_dir / "weights_fp16.pt"
        manifest_file = target_dir / "manifest.json"

        py_file.write_text(py_src, encoding="utf-8")
        torch.save(compiler.buffers, str(pt_file))

        # Verify generated module ONLY on `meta` device + `torch.fx.symbolic_trace` (NO inference run!)
        verification = verify_generated_module_on_meta(py_file, spec["batches_to_verify"])
        if not verification["meta_verified"]:
            raise RuntimeError(f"Meta verification failed for {slug}: {verification}")

        emitted_hist = Counter(r["op_type"] for r in compiler.layer_records)
        cat_hist = Counter(r["category"] for r in compiler.layer_records)
        mac_by_op: Counter[str] = Counter()
        for r in compiler.layer_records:
            if r["macs"]:
                mac_by_op[r["op_type"]] += r["macs"]

        manifest = {
            "slug": slug,
            "class_name": spec["class_name"],
            "group": spec["group"],
            "source_onnx": spec["onnx_rel"],
            "note": spec["note"],
            "inputs": meta_summary["inputs"],
            "outputs": meta_summary["outputs"],
            "emitted_layer_count": meta_summary["emitted_ops"],
            "fused_batchnorm_count": meta_summary["fused_bn_count"],
            "total_macs_b1": meta_summary["total_macs"],
            "total_gflops_b1": meta_summary["total_gflops"],
            "gflops_by_op_b1": {k: round(2.0 * v / 1e9, 4) for k, v in mac_by_op.items()},
            "weight_fp16_mb": round(meta_summary["weight_fp16_bytes"] / (1024 * 1024), 2),
            "fits_spyre_64mb_l3_scratchpad": (meta_summary["weight_fp16_bytes"] / (1024 * 1024)) <= 64.0,
            "emitted_op_histogram": dict(sorted(emitted_hist.items(), key=lambda kv: (-kv[1], kv[0]))),
            "emitted_category_histogram": dict(sorted(cat_hist.items(), key=lambda kv: (-kv[1], kv[0]))),
            "meta_verification": verification,
            "layers": compiler.layer_records,
        }
        manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        # Keep top-level summary lightweight (exclude full per-layer array from global index)
        summary_copy = {k: v for k, v in manifest.items() if k != "layers"}
        exported_manifests.append(summary_copy)
        print(
            f"     OK: layers={manifest['emitted_layer_count']} (fused_bn={manifest['fused_batchnorm_count']}), "
            f"GFLOPs={manifest['total_gflops_b1']}, FP16={manifest['weight_fp16_mb']} MB, "
            f"FX_nodes={verification['fx_call_nodes']}, batches={verification['supported_static_batches_in_b1_graph']}"
        )

    # Save master index inside compile kit and full audit report in reports/
    kit_index = {
        "schema_version": 1,
        "purpose": "IBM Power11 Spyre Offline Compile & Layer Statistics Kit (No Inference Execution)",
        "models": exported_manifests,
    }
    (kit_dir / "kit_index.json").write_text(json.dumps(kit_index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    audit_out = Path(args.audit_out)
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    full_report = {
        "onnx_root": str(onnx_root),
        "raw_onnx_audit": audit_results,
        "exported_spyre_targets": exported_manifests,
    }
    audit_out.write_text(json.dumps(full_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved full audit JSON -> {audit_out}")
    print(f"Saved Spyre compile kit index -> {kit_dir / 'kit_index.json'}")


if __name__ == "__main__":
    main()
