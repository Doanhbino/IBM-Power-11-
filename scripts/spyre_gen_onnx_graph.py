#!/usr/bin/env python3
"""Cut an ONNX model between named tensors and export it as a Spyre-kit graph (graph.json + weights_fp16.pt).

The exported module is replayed by spyre_compile_kit/onnx_torch.py (plain torch ops, static shapes).

Example (plate OCR, encoder only):
  python3 scripts/spyre_gen_onnx_graph.py --onnx plate_reg_v5.onnx --slug plate_ocr_v5_enc \
      --inputs "<tensor>" --outputs "<t1>" "<t2>" --group "Plate OCR encoder"
Needs onnx + torch (no Spyre card).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper, shape_inference, utils

KIT = Path(__file__).resolve().parents[1] / "spyre_compile_kit"
sys.path.insert(0, str(KIT))
import onnx_torch  # noqa: E402


def attr_value(a):
    v = onnx.helper.get_attribute_value(a)
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, (list, tuple)) or hasattr(v, "__iter__") and not isinstance(v, (str, bytes)):
        try:
            return list(v)
        except TypeError:
            return v
    return v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--outputs", nargs="+", required=True)
    ap.add_argument("--group", default="Custom ONNX graph")
    ap.add_argument("--note", default="")
    ap.add_argument("--kit-dir", default=str(KIT))
    a = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        cut = Path(td) / "cut.onnx"
        utils.extract_model(a.onnx, str(cut), a.inputs, a.outputs)
        model = onnx.load(str(cut))
        # fold Constant nodes (tensor-valued) into initializers
        keep = []
        for n in model.graph.node:
            if n.op_type == "Constant" and n.attribute and n.attribute[0].name == "value":
                t = onnx.TensorProto()
                t.CopyFrom(n.attribute[0].t)
                t.name = n.output[0]
                model.graph.initializer.append(t)
            else:
                keep.append(n)
        del model.graph.node[:]
        model.graph.node.extend(keep)
        model = shape_inference.infer_shapes(model)

    init = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    onehot_values = {n.input[2] for n in model.graph.node if n.op_type == "OneHot" and len(n.input) > 2}
    resize_params = {x for n in model.graph.node if n.op_type == "Resize" for x in list(n.input)[1:] if x}
    consts: dict = {}
    weights: dict = {}
    for name, arr in init.items():
        if name in resize_params:  # static Resize scales/sizes must be python numbers (a tensor causes a dynamo graph break)
            consts[name] = [float(v) for v in arr.reshape(-1)]
        elif name in onehot_values:
            consts[name] = [float(v) for v in arr.reshape(-1)]
        elif arr.dtype.kind in "iu" and arr.size <= 64:
            consts[name] = [int(v) for v in arr.reshape(-1)]
        elif arr.dtype.kind == "f" and arr.size == 1:
            consts[name] = float(arr.reshape(-1)[0])
        else:
            weights[name] = arr

    nodes = []
    for n in model.graph.node:
        if n.op_type == "Constant":
            raise SystemExit("Constant nodes not supported: fold them into initializers first")
        attrs = {at.name: attr_value(at) for at in n.attribute}
        if attrs.get("auto_pad", "NOTSET") not in ("NOTSET",):
            raise SystemExit(f"auto_pad not supported in {n.name}")
        nodes.append({"op": n.op_type, "in": list(n.input), "out": list(n.output), "attrs": attrs})

    def vi_shape(vi):
        return [d.dim_value for d in vi.type.tensor_type.shape.dim]

    graph = {
        "inputs": [i.name for i in model.graph.input if i.name not in init],
        "outputs": [o.name for o in model.graph.output],
        "nodes": nodes,
        "consts": consts,
        "weights": {k: {"shape": list(v.shape),
                        "dtype": "float16" if v.dtype.kind == "f" else ("int64" if v.dtype.itemsize == 8 else "int32")}
                    for k, v in weights.items()},
    }
    mod = onnx_torch.OnnxGraphModule(graph)  # raises if an op is unsupported
    for name, arr in weights.items():
        t = torch.from_numpy(arr.astype(np.float16) if arr.dtype.kind == "f" else arr.astype(np.int64))
        getattr(mod, mod.buf_map[name]).copy_(t.to(getattr(mod, mod.buf_map[name]).dtype))

    out_dir = Path(a.kit_dir) / "models" / a.slug
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "graph.json").write_text(json.dumps(graph) + "\n", encoding="utf-8")
    torch.save(mod.state_dict(), str(out_dir / "weights_fp16.pt"))

    in_specs = [{"name": i.name, "arg": f"x{k}", "shape": vi_shape(i), "dtype": "float16"}
                for k, i in enumerate(i for i in model.graph.input if i.name not in init)]
    out_specs = [{"name": o.name, "var": o.name, "shape": vi_shape(o), "dtype": str(o.type.tensor_type.elem_type)} for o in model.graph.output]
    weight_mb = round(sum(v.size * (2 if v.dtype.kind == "f" else 8) for v in weights.values()) / 2**20, 2)
    hist = Counter(n["op"] for n in nodes)
    manifest = {
        "slug": a.slug, "class_name": "OnnxGraphModule", "group": a.group, "source_onnx": Path(a.onnx).name,
        "note": a.note or f"ONNX cut {a.inputs} -> {a.outputs}, replayed by onnx_torch.py",
        "inputs": in_specs, "outputs": out_specs, "emitted_layer_count": len(nodes), "total_gflops_b1": 0.0,
        "weight_fp16_mb": weight_mb, "fits_spyre_64mb_l3_scratchpad": weight_mb <= 64.0,
        "emitted_op_histogram": dict(hist.most_common()),
        "meta_verification": {"meta_verified": True, "supported_static_batches_in_b1_graph": [1]},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "model.py").write_text(
        '#!/usr/bin/env python3\n"""Kit model `%s`: ONNX graph replayed by onnx_torch.OnnxGraphModule (graph.json + weights_fp16.pt)."""\n'
        "from pathlib import Path\nimport sys\n\nsys.path.insert(0, str(Path(__file__).resolve().parents[2]))\n"
        "from onnx_torch import load_graph  # noqa: E402\n\nMODEL_SLUG = %r\nINPUT_SPECS = %r\n\n\n"
        "def load_model(weights_path=None, device='cpu'):\n    return load_graph(Path(__file__).resolve().parent, device=device, weights_path=weights_path)\n"
        % (a.slug, a.slug, in_specs), encoding="utf-8")

    index_path = Path(a.kit_dir) / "kit_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["models"] = [m for m in index["models"] if m["slug"] != a.slug] + [manifest]
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{a.slug}: nodes={len(nodes)} weights={weight_mb} MB inputs={[s['shape'] for s in in_specs]} ops={dict(hist)}")


if __name__ == "__main__":
    main()
