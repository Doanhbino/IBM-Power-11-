#!/usr/bin/env python3
"""IBM Spyre Compile-Only & Layer Statistics Probe (NO Inference / NO Dataset Execution).

Runs in two modes:
  1. `--mode fx-audit` (Pure Meta-Tensor & TorchDynamo Graph Capture):
     - Zero data allocation, zero inference execution (`torch.device('meta')`).
     - Counts PyTorch FX / ATen decomposed layers, verifies 0 graph breaks, checks static shapes.
  2. `--mode sendnn-compile` (Inside `vllm-spyre` container on IBM Power11):
     - Triggers `torch_sendnn` (`COMPILATION_MODE=offline`) graph compilation ONLY.
     - Intercepts the FX GraphModule passed to `sendnn`, logs exact ATen operator statistics,
       measures offline compilation time, and automatically parses `/tmp/spyre-ffdc-*` if any
       operator fails compilation.
     - Optional `--probe-ops` compiles 14 isolated Vision micro-operators to build an exact
       Spyre Vision Operator Support Matrix.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def load_kit_module(model_dir: Path, device: str = "meta", load_weights: bool = False) -> tuple[nn.Module, dict[str, Any]]:
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    py_path = model_dir / "model.py"
    spec = importlib.util.spec_from_file_location(f"spyre_gen_{manifest['slug']}", str(py_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    weights_path = (model_dir / "weights_fp16.pt") if (load_weights and device != "meta") else None
    model = mod.load_model(weights_path=weights_path, device=device)
    return model, manifest


def collect_latest_spyre_ffdc(since_ts: float) -> list[str]:
    """Scan `/tmp/spyre-ffdc-*` created after `since_ts` for real C++ compiler error lines."""
    findings: list[str] = []
    pattern_re = re.compile(r"(DtException|what\(\)|ERRR|Error|Unsupported|not supported|compile_graph)", re.IGNORECASE)
    for path_str in sorted(glob.glob("/tmp/spyre-ffdc-*")):
        p = Path(path_str)
        try:
            if p.stat().st_mtime < since_ts - 1.0:
                continue
            files = [p] if p.is_file() else sorted(p.rglob("*"))
            for fp in files[:20]:
                if not fp.is_file() or fp.stat().st_size > 8 * 1024 * 1024:
                    continue
                for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                    if pattern_re.search(line):
                        findings.append(f"{fp.name}: {line.strip()[:240]}")
                        if len(findings) >= 15:
                            return findings
        except Exception:
            continue
    return findings


def analyze_fx_and_dynamo(model: nn.Module, input_shape: list[int]) -> dict[str, Any]:
    """Capture FX & TorchDynamo layer statistics on `meta` tensor without executing compute."""
    x_meta = torch.empty(tuple(input_shape), dtype=torch.float16, device="meta")

    # 1. Symbolic FX graph
    fx_hist: Counter[str] = Counter()
    fx_total = 0
    try:
        gm = torch.fx.symbolic_trace(model)
        for n in gm.graph.nodes:
            if n.op in ("call_function", "call_method", "call_module"):
                fx_total += 1
                name = n.target if isinstance(n.target, str) else getattr(n.target, "__name__", str(n.target))
                fx_hist[name] += 1
    except Exception as exc:
        fx_hist[f"symbolic_trace_error:{exc}"] = 1

    # 2. TorchDynamo graph capture audit (0 compute on meta tensor!)
    dynamo_graphs = 0
    dynamo_breaks = 0
    break_reasons: list[str] = []
    aten_hist: Counter[str] = Counter()
    aten_total = 0
    try:
        torch._dynamo.reset()
        captured_gms: list[torch.fx.GraphModule] = []

        def meta_capture_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
            captured_gms.append(gm)
            return gm.forward

        compiled_fn = torch.compile(model, backend=meta_capture_backend, dynamic=False)
        with torch.no_grad():
            _ = compiled_fn(x_meta)

        dynamo_graphs = len(captured_gms)
        dynamo_breaks = max(0, dynamo_graphs - 1)
        for gm in captured_gms:
            for n in gm.graph.nodes:
                if n.op in ("call_function", "call_method", "call_module"):
                    aten_total += 1
                    name = n.target if isinstance(n.target, str) else getattr(n.target, "__name__", str(n.target))
                    aten_hist[name] += 1
    except Exception as exc:
        break_reasons.append(str(exc))

    return {
        "input_shape": input_shape,
        "fx_total_ops": fx_total,
        "fx_op_histogram": dict(sorted(fx_hist.items(), key=lambda kv: (-kv[1], kv[0]))),
        "dynamo_subgraph_count": dynamo_graphs,
        "dynamo_graph_breaks": dynamo_breaks,
        "dynamo_captured_ops": aten_total,
        "dynamo_op_histogram": dict(sorted(aten_hist.items(), key=lambda kv: (-kv[1], kv[0]))),
        "dynamo_notes": break_reasons,
    }


def compile_single_on_sendnn(model: nn.Module, input_shape: list[int], backend_name: str = "sendnn") -> dict[str, Any]:
    """Trigger `torch_sendnn` offline graph compilation & intercept FX layer stats."""
    torch._dynamo.reset()
    try:
        import torch_sendnn  # noqa: F401
    except ImportError:
        pass

    available = torch._dynamo.list_backends()
    if backend_name not in available:
        return {
            "status": "SKIPPED_BACKEND_UNAVAILABLE",
            "requested_backend": backend_name,
            "available_backends": available,
            "hint": "Run inside registry.redhat.io/rhaiis/vllm-spyre-rhel9:3.3 after `source spyre_env.sh <card>`.",
        }

    inner_backend = torch._dynamo.lookup_backend(backend_name)
    subgraphs_sent: list[dict[str, Any]] = []
    backend_compile_s = 0.0

    def inspecting_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
        nonlocal backend_compile_s
        op_hist: Counter[str] = Counter()
        total_ops = 0
        for n in gm.graph.nodes:
            if n.op in ("call_function", "call_method", "call_module"):
                total_ops += 1
                tname = n.target if isinstance(n.target, str) else getattr(n.target, "__name__", str(n.target))
                op_hist[tname] += 1
        subgraphs_sent.append({
            "subgraph_index": len(subgraphs_sent),
            "total_ops": total_ops,
            "op_histogram": dict(sorted(op_hist.items(), key=lambda kv: (-kv[1], kv[0]))),
        })
        t0 = time.perf_counter()
        compiled = inner_backend(gm, example_inputs)
        backend_compile_s += time.perf_counter() - t0
        return compiled

    x_dummy = torch.zeros(tuple(input_shape), dtype=torch.float16, device="cpu")
    since_ts = time.time()
    t_wall0 = time.perf_counter()
    try:
        compiled_model = torch.compile(model, backend=inspecting_backend, dynamic=False)
        # Single trace/compile trigger required by PyTorch 2.x lazy `torch.compile` to invoke `sendnn` compile_graph
        with torch.no_grad():
            _ = compiled_model(x_dummy)
        wall_s = time.perf_counter() - t_wall0
        return {
            "status": "COMPILE_OK",
            "backend": backend_name,
            "input_shape": input_shape,
            "compile_wall_seconds": round(wall_s, 3),
            "backend_callback_seconds": round(backend_compile_s, 3),
            "subgraphs_compiled": len(subgraphs_sent),
            "subgraphs": subgraphs_sent,
        }
    except Exception as exc:
        wall_s = time.perf_counter() - t_wall0
        ffdc_lines = collect_latest_spyre_ffdc(since_ts)
        return {
            "status": "COMPILE_FAILED",
            "backend": backend_name,
            "input_shape": input_shape,
            "compile_wall_seconds": round(wall_s, 3),
            "subgraphs_attempted": subgraphs_sent,
            "python_error": f"{type(exc).__name__}: {exc}",
            "spyre_ffdc_diagnostics": ffdc_lines,
        }


def build_micro_op_probes() -> list[tuple[str, nn.Module, list[int]]]:
    """14 isolated Vision micro-modules to test exact per-operator support on Spyre `torch_sendnn`."""

    class OpWrap(nn.Module):
        def __init__(self, fn, buffers: dict[str, torch.Tensor] | None = None):
            super().__init__()
            self._fn = fn
            for k, v in (buffers or {}).items():
                self.register_buffer(k, v)

        def forward(self, x):
            return self._fn(self, x)

    return [
        ("Conv2d_3x3", OpWrap(lambda s, x: F.conv2d(x, s.w, s.b, stride=1, padding=1),
                              {"w": torch.zeros((32, 16, 3, 3), dtype=torch.float16), "b": torch.zeros((32,), dtype=torch.float16)}), [1, 16, 64, 64]),
        ("Conv2d_Depthwise", OpWrap(lambda s, x: F.conv2d(x, s.w, s.b, stride=1, padding=1, groups=16),
                                    {"w": torch.zeros((16, 1, 3, 3), dtype=torch.float16), "b": torch.zeros((16,), dtype=torch.float16)}), [1, 16, 64, 64]),
        ("Linear_Gemm", OpWrap(lambda s, x: F.linear(x, s.w, s.b),
                               {"w": torch.zeros((256, 128), dtype=torch.float16), "b": torch.zeros((256,), dtype=torch.float16)}), [1, 64, 128]),
        ("MatMul_4D_Attention", OpWrap(lambda s, x: torch.matmul(x, x.permute(0, 1, 3, 2))), [1, 6, 128, 64]),
        ("LayerNorm", OpWrap(lambda s, x: F.layer_norm(x, (256,), s.w, s.b, 1e-5),
                             {"w": torch.ones((256,), dtype=torch.float16), "b": torch.zeros((256,), dtype=torch.float16)}), [1, 128, 256]),
        ("PRelu_Aroface", OpWrap(lambda s, x: F.prelu(x, s.w),
                                 {"w": torch.full((16,), 0.25, dtype=torch.float16)}), [1, 16, 64, 64]),
        ("SiLU_YOLO", OpWrap(lambda s, x: x * torch.sigmoid(x)), [1, 16, 64, 64]),
        ("GELU_Erf_DETR", OpWrap(lambda s, x: 0.5 * x * (1.0 + torch.erf(x * 0.70710678))), [1, 128, 256]),
        ("Softmax", OpWrap(lambda s, x: F.softmax(x, dim=-1)), [1, 6, 128, 128]),
        ("MaxPool2d", OpWrap(lambda s, x: F.max_pool2d(x, kernel_size=5, stride=1, padding=2)), [1, 16, 64, 64]),
        ("AvgPool2d", OpWrap(lambda s, x: F.avg_pool2d(x, kernel_size=2, stride=2, padding=0)), [1, 16, 64, 64]),
        ("Interpolate_Nearest_2x", OpWrap(lambda s, x: F.interpolate(x, scale_factor=(2.0, 2.0), mode="nearest")), [1, 16, 32, 32]),
        ("Interpolate_Nearest_Size", OpWrap(lambda s, x: F.interpolate(x, size=(64, 64), mode="nearest")), [1, 16, 32, 32]),
        ("TopK_QuerySelect", OpWrap(lambda s, x: torch.topk(x, k=300, dim=-1).values), [1, 1296]),
        ("GridSample_Bilinear_DeformAttn", OpWrap(lambda s, x: F.grid_sample(x, s.g, mode="bilinear", padding_mode="zeros", align_corners=False),
                                                  {"g": torch.zeros((1, 300, 4, 2), dtype=torch.float16)}), [1, 32, 40, 40]),
    ]


def render_markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        "# Báo cáo Thống kê Layer & Kết quả Compile Probe trên IBM Spyre",
        "",
        f"- **Chế độ chạy:** `{report['mode']}` (Chỉ thống kê đồ thị & biên dịch, **không chạy suy luận/benchmark**)",
        f"- **PyTorch:** `{report['pytorch_version']}` | **Kiến trúc máy:** `{report['machine']}`",
        f"- **COMPILATION_MODE:** `{report['env'].get('COMPILATION_MODE', 'unset')}` | **Card PCIe:** `{report['env'].get('AIU_WORLD_RANK_0', 'unset')}`",
        "",
        "## 1. Bảng tổng hợp các Model trong Kit",
        "",
        "| Model (`slug`) | Nhóm bài toán | Input Shape (FP16) | Số Layer phát sinh | FX / Dynamo Ops | Graph Breaks | GFLOPs (B=1) | Trọng số FP16 | Vừa 64MB L3 Spyre? | Trạng thái Compile |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for m in report["models"]:
        fa = m["fx_audit_b1"]
        comp_list = m.get("compile_results", [])
        comp_str = "Chưa gọi sendnn (fx-audit)" if not comp_list else ", ".join(
            f"B={c['batch']}: **{c['status']}** ({c.get('compile_wall_seconds', '-')}s)" for c in comp_list
        )
        l3_ok = "Có" if m["fits_spyre_64mb_l3_scratchpad"] else "Không (đọc LPDDR5)"
        lines.append(
            f"| `{m['slug']}` | {m['group']} | `{fa['input_shape']}` | {m['emitted_layer_count']} | "
            f"{fa['fx_total_ops']} / {fa['dynamo_captured_ops']} | {fa['dynamo_graph_breaks']} | "
            f"{m['total_gflops_b1']:.2f} | {m['weight_fp16_mb']:.2f} MB | {l3_ok} | {comp_str} |"
        )

    if report.get("micro_op_matrix"):
        lines.extend([
            "",
            "## 2. Ma trận Tương thích Toán tử Thị giác (Micro-Operator Compile Matrix)",
            "",
            "| Toán tử Vision | Input Shape | Trạng thái `sendnn` | Thời gian biên dịch (s) | Ghi chú / Lỗi FFDC |",
            "|---|---|---|---:|---|",
        ])
        for row in report["micro_op_matrix"]:
            note = row.get("python_error", "OK")
            if row.get("spyre_ffdc_diagnostics"):
                note += " | " + row["spyre_ffdc_diagnostics"][0]
            lines.append(
                f"| `{row['op_name']}` | `{row['input_shape']}` | **{row['status']}** | "
                f"{row.get('compile_wall_seconds', '-')} | {note[:140]} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kit-dir", default=str(Path(__file__).resolve().parent), help="Path to spyre_compile_kit root")
    ap.add_argument("--mode", choices=["fx-audit", "sendnn-compile"], default="fx-audit")
    ap.add_argument("--backend", default="sendnn", help="torch.compile backend in sendnn-compile mode")
    ap.add_argument("--models", nargs="*", help="Subset of model slugs to process (default: all)")
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[1], help="Static batch sizes to compile")
    ap.add_argument("--probe-ops", action="store_true", help="Also compile 14 isolated Vision micro-operators")
    ap.add_argument("--output-dir", default="compile_probe_results", help="Directory to write JSON + Markdown report")
    args = ap.parse_args()

    kit_dir = Path(args.kit_dir).resolve()
    models_root = kit_dir / "models"
    if not models_root.exists():
        # Fallback if invoked from repo root `scripts/spyre_compile_probe.py`
        alt = kit_dir.parent / "dist" / "spyre_compile_kit" / "models"
        if alt.exists():
            kit_dir = alt.parent
            models_root = alt
        else:
            raise FileNotFoundError(f"Cannot locate `models/` directory under {kit_dir}")

    index_data = json.loads((kit_dir / "kit_index.json").read_text(encoding="utf-8"))
    selected_slugs = set(args.models) if args.models else {m["slug"] for m in index_data["models"]}

    report: dict[str, Any] = {
        "mode": args.mode,
        "pytorch_version": torch.__version__,
        "machine": os.uname().machine,
        "env": {
            k: os.environ.get(k)
            for k in ("AIU_WORLD_RANK_0", "SENLIB_CONFIG_FILE", "COMPILATION_MODE", "TORCH_DEVICE_BACKEND_AUTOLOAD")
            if os.environ.get(k) is not None
        },
        "models": [],
        "micro_op_matrix": [],
    }

    for item in index_data["models"]:
        slug = item["slug"]
        if slug not in selected_slugs:
            continue
        mdir = models_root / slug
        print(f"[{args.mode}] Analyzing `{slug}` ({item['group']})...")

        # Always collect zero-compute Meta/FX/Dynamo layer stats first
        meta_model, manifest = load_kit_module(mdir, device="meta", load_weights=False)
        base_shape = list(manifest["inputs"][0]["shape"])
        fx_audit = analyze_fx_and_dynamo(meta_model, base_shape)
        print(
            f"  FX ops={fx_audit['fx_total_ops']}, Dynamo ops={fx_audit['dynamo_captured_ops']}, "
            f"subgraphs={fx_audit['dynamo_subgraph_count']}, breaks={fx_audit['dynamo_graph_breaks']}"
        )

        compile_results: list[dict[str, Any]] = []
        if args.mode == "sendnn-compile":
            supported_batches = set(manifest["meta_verification"]["supported_static_batches_in_b1_graph"])
            cpu_model, _ = load_kit_module(mdir, device="cpu", load_weights=True)
            for b in args.batch_sizes:
                if b not in supported_batches:
                    compile_results.append({
                        "batch": b,
                        "status": "SKIPPED_STATIC_B1_EXPORT",
                        "note": f"Source ONNX has hardcoded batch=1 shapes; supported batches={sorted(supported_batches)}",
                    })
                    continue
                b_shape = [b] + base_shape[1:]
                print(f"  -> Compiling `{slug}` with backend={args.backend!r}, static shape={b_shape}...")
                res = compile_single_on_sendnn(cpu_model, b_shape, backend_name=args.backend)
                res["batch"] = b
                compile_results.append(res)
                print(f"     Result: {res['status']} ({res.get('compile_wall_seconds', '-')} s)")
                if res["status"] != "COMPILE_OK" and res.get("python_error"):
                    print(f"     Error : {res['python_error'][:240]}")

        report["models"].append({
            "slug": slug,
            "group": manifest["group"],
            "source_onnx": manifest["source_onnx"],
            "emitted_layer_count": manifest["emitted_layer_count"],
            "total_gflops_b1": manifest["total_gflops_b1"],
            "weight_fp16_mb": manifest["weight_fp16_mb"],
            "fits_spyre_64mb_l3_scratchpad": manifest["fits_spyre_64mb_l3_scratchpad"],
            "emitted_op_histogram": manifest["emitted_op_histogram"],
            "fx_audit_b1": fx_audit,
            "compile_results": compile_results,
        })

    if args.probe_ops and args.mode == "sendnn-compile":
        print(f"\n[probe-ops] Compiling 14 isolated Vision micro-operators on backend={args.backend!r}...")
        for op_name, op_mod, shape in build_micro_op_probes():
            op_mod.eval()
            res = compile_single_on_sendnn(op_mod, shape, backend_name=args.backend)
            res["op_name"] = op_name
            report["micro_op_matrix"].append(res)
            print(f"  {op_name:32s}: {res['status']} ({res.get('compile_wall_seconds', '-')} s)")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out = out_dir / "compile_probe_report.json"
    md_out = out_dir / "compile_probe_summary.md"
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown_summary(report), encoding="utf-8")
    print(f"\nSaved JSON report     -> {json_out}")
    print(f"Saved Markdown report -> {md_out}")


if __name__ == "__main__":
    main()
