#!/usr/bin/env python3
"""YOLOv5 (.pt checkpoint, v6.x layers) -> Spyre kit model (BatchNorm folded, fp16 weights, head cut before decode).

Safe loading: the checkpoint is a pickle. Its globals were checked statically (pickletools, nothing but torch / models.yolo /
models.common / pathlib / collections), and the two yolov5 modules are replaced here by empty stand-in classes, so no code
from the file is executed. Run it in an isolated venv with `python -I`.

  python -I scripts/spyre_gen_yolov5_pt.py --pt plate_yolov5_v10.pt --slug plate_yolov5n_640 --hw 640 --group "Plate detector"
Writes spyre_compile_kit/models/<slug>/{graph.json,weights_fp16.pt,manifest.json,model.py,decode.json} and kit_index.json.
decode.json: nc, class names, anchors in pixels, strides (used by yolov5_decode.py)."""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

KIT = Path(__file__).resolve().parents[1] / "spyre_compile_kit"
sys.path.insert(0, str(KIT))


def load_checkpoint(pt: str):
    models, yolo, common = types.ModuleType("models"), types.ModuleType("models.yolo"), types.ModuleType("models.common")
    for n in ("Conv", "C3", "Bottleneck", "SPPF", "Concat"):
        setattr(common, n, type(n, (nn.Module,), {}))
    for n in ("Detect", "DetectionModel"):
        setattr(yolo, n, type(n, (nn.Module,), {}))
    sys.modules.update({"models": models, "models.yolo": yolo, "models.common": common})
    ck = torch.load(pt, map_location="cpu", weights_only=False)
    return ck["ema"] if ck.get("ema") is not None else ck["model"]


def conv_spec(c):  # stand-in models.common.Conv -> dict
    k = c.conv.kernel_size[0]
    return {"c1": c.conv.in_channels, "c2": c.conv.out_channels, "k": k, "s": c.conv.stride[0], "p": c.conv.padding[0]}


def build_spec(seq) -> dict:
    layers = []
    for l in seq:
        t, f = type(l).__name__, l.f
        if t == "Conv":
            layers.append({"t": t, "f": f, "conv": conv_spec(l)})
        elif t == "C3":
            layers.append({"t": t, "f": f, "cv1": conv_spec(l.cv1), "cv2": conv_spec(l.cv2), "cv3": conv_spec(l.cv3),
                           "m": [{"cv1": conv_spec(b.cv1), "cv2": conv_spec(b.cv2), "add": bool(b.add)} for b in l.m]})
        elif t == "SPPF":
            k = l.m.kernel_size if isinstance(l.m.kernel_size, int) else l.m.kernel_size[0]
            layers.append({"t": t, "f": f, "cv1": conv_spec(l.cv1), "cv2": conv_spec(l.cv2), "k": k})
        elif t == "Upsample":
            assert l.mode == "nearest", l.mode
            layers.append({"t": t, "f": f, "scale": int(l.scale_factor)})
        elif t == "Concat":
            layers.append({"t": t, "f": f})
        elif t == "Detect":
            layers.append({"t": t, "f": f, "convs": [{"c1": c.in_channels, "c2": c.out_channels} for c in l.m]})
        else:
            raise NotImplementedError(t)
    return {"layers": layers}


def fused_state(src_sd: dict, bn_eps: dict, mine: nn.Module) -> dict:
    out = {}
    for name, sub in mine.named_modules():
        if not isinstance(sub, nn.Conv2d):
            continue
        base = "model." + name[len("layers."):]                     # layers.2.cv1.conv -> model.2.cv1.conv
        if base + ".weight" in src_sd and (base[: -len(".conv")] + ".bn.weight") in src_sd:
            bn = base[: -len(".conv")] + ".bn"
            w = src_sd[base + ".weight"].float()
            g, b, mu, var = (src_sd[bn + s].float() for s in (".weight", ".bias", ".running_mean", ".running_var"))
            inv = g / torch.sqrt(var + bn_eps[bn])
            out[name + ".weight"], out[name + ".bias"] = (w * inv[:, None, None, None]).half(), (b - mu * inv).half()
        else:                                                         # Detect 1x1 convs: plain conv with bias
            out[name + ".weight"], out[name + ".bias"] = src_sd[base + ".weight"].half(), src_sd[base + ".bias"].half()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pt", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--hw", type=int, default=640)
    ap.add_argument("--group", default="YOLOv5 detector")
    ap.add_argument("--kit-dir", default=str(KIT))
    a = ap.parse_args()
    m = load_checkpoint(a.pt)
    seq = m.model
    spec = build_spec(seq)
    from yolov5_torch import YoloV5
    mine = YoloV5(spec)
    bn_eps = {n: mod.eps for n, mod in m.named_modules() if isinstance(mod, nn.BatchNorm2d)}
    state = fused_state({k: v for k, v in m.state_dict().items()}, {"model." + k[len("layers."):] if False else k: v for k, v in bn_eps.items()}, mine)
    mine.load_state_dict(state, strict=True)
    det = seq[-1]
    strides = [int(s) for s in m.stride.tolist()]
    anchors_px = [[[float(det.anchors[i][j][0] * strides[i]), float(det.anchors[i][j][1] * strides[i])] for j in range(det.na)]
                  for i in range(det.nl)]
    names = {int(k): v for k, v in m.names.items()} if isinstance(m.names, dict) else dict(enumerate(m.names))
    out_dir = Path(a.kit_dir) / "models" / a.slug
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "graph.json").write_text(json.dumps(spec) + "\n", encoding="utf-8")
    (out_dir / "decode.json").write_text(json.dumps({"nc": int(det.nc), "names": names, "strides": strides, "anchors_px": anchors_px,
                                                     "imgsz": a.hw}, indent=1) + "\n", encoding="utf-8")
    torch.save({k: v.contiguous() for k, v in mine.state_dict().items()}, out_dir / "weights_fp16.pt")
    x = torch.zeros(1, 3, a.hw, a.hw)
    with torch.no_grad():
        heads = mine.float()(x)
    nparam = sum(p.numel() for p in mine.parameters())
    manifest = {
        "slug": a.slug, "class_name": "YoloV5", "group": a.group, "source_pt": Path(a.pt).name,
        "note": f"YOLOv5 {Path(a.pt).name}, nc={det.nc} {names}, BN folded; outputs are the 3 raw Detect convs (CPU decode: yolov5_decode.py)",
        "inputs": [{"name": "images", "arg": "x", "shape": [1, 3, a.hw, a.hw], "dtype": "float16"}],
        "outputs": [{"name": f"head{i}", "shape": list(h.shape), "dtype": "float16"} for i, h in enumerate(heads)],
        "emitted_layer_count": len(spec["layers"]), "params": nparam, "weight_fp16_mb": round(nparam * 2 / 2**20, 2),
        "fits_spyre_64mb_l3_scratchpad": True,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "model.py").write_text(
        '#!/usr/bin/env python3\n"""Kit model `%s`: YOLOv5 from graph.json + weights_fp16.pt (yolov5_torch.py)."""\n'
        "from pathlib import Path\nimport sys\n\nsys.path.insert(0, str(Path(__file__).resolve().parents[2]))\n"
        "from yolov5_torch import load_graph  # noqa: E402\n\nMODEL_SLUG = %r\nINPUT_SPECS = %r\n\n\n"
        "def load_model(weights_path=None, device='cpu'):\n    return load_graph(Path(__file__).resolve().parent, device=device, weights_path=weights_path)\n"
        % (a.slug, a.slug, manifest["inputs"]), encoding="utf-8")
    idx_path = Path(a.kit_dir) / "kit_index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    idx["models"] = [e for e in idx["models"] if e["slug"] != a.slug] + [manifest]
    idx_path.write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
    print(f"{a.slug}: layers={len(spec['layers'])} params={nparam} fp16 {manifest['weight_fp16_mb']} MB heads={[list(h.shape) for h in heads]} nc={det.nc} names={names}")


if __name__ == "__main__":
    main()
