#!/usr/bin/env python3
"""Generate extra static-shape Spyre kit models from a TARGET_SPECS entry at other input sizes.

Example:  python3 scripts/spyre_gen_variant.py --base scrfd_10g_spyre_cut --hw 512 480 320
Writes spyre_compile_kit/models/<base>_<hw>/{model.py,manifest.json,weights_fp16.pt} and registers them in
spyre_compile_kit/kit_index.json (weights are not tracked by git).
Needs onnx + torch (no Spyre card).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
import onnx  # noqa: E402
import spyre_model_compiler as smc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="slug of an existing TARGET_SPECS entry")
    ap.add_argument("--hw", type=int, nargs="+", required=True, help="square input sizes, e.g. 512 480 320")
    ap.add_argument("--onnx-root", default="/home/doanh/onnx_models")
    ap.add_argument("--kit-dir", default="spyre_compile_kit")
    a = ap.parse_args()

    spec = next(s for s in smc.TARGET_SPECS if s["slug"] == a.base)
    kit = Path(a.kit_dir)
    index_path = kit / "kit_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    for size in a.hw:
        slug = f"{a.base}_{size}"
        onnx_model = onnx.load(str(Path(a.onnx_root) / spec["onnx_rel"]))
        comp = smc.MetaGraphCompiler(onnx_model, batch_size=1, default_hw=(size, size),
                                     output_override=spec["output_override"], fuse_bn=True)
        meta = comp.compile_meta()
        src = comp.emit_python_source(spec["class_name"] + f"{size}", slug, meta)
        d = kit / "models" / slug
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.py").write_text(src, encoding="utf-8")
        torch.save(comp.buffers, str(d / "weights_fp16.pt"))
        ver = smc.verify_generated_module_on_meta(d / "model.py", spec["batches_to_verify"])
        if not ver["meta_verified"]:
            raise SystemExit(f"meta verification failed for {slug}: {ver}")
        hist = Counter(r["op_type"] for r in comp.layer_records)
        manifest = {
            "slug": slug, "class_name": spec["class_name"] + f"{size}", "group": spec["group"],
            "source_onnx": spec["onnx_rel"], "note": f"{spec['note']} Static input {size}x{size}.",
            "inputs": meta["inputs"], "outputs": meta["outputs"], "emitted_layer_count": meta["emitted_ops"],
            "fused_batchnorm_count": meta["fused_bn_count"], "total_macs_b1": meta["total_macs"],
            "total_gflops_b1": meta["total_gflops"],
            "weight_fp16_mb": round(meta["weight_fp16_bytes"] / (1024 * 1024), 2),
            "fits_spyre_64mb_l3_scratchpad": meta["weight_fp16_bytes"] / (1024 * 1024) <= 64.0,
            "emitted_op_histogram": dict(sorted(hist.items(), key=lambda kv: (-kv[1], kv[0]))),
            "meta_verification": ver,
        }
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        index["models"] = [m for m in index["models"] if m["slug"] != slug] + [manifest]
        print(f"{slug}: GFLOPs={manifest['total_gflops_b1']} FP16={manifest['weight_fp16_mb']} MB inputs={meta['inputs'][0]['shape']} batches={ver['supported_static_batches_in_b1_graph']}")
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
