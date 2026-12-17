#!/usr/bin/env python3
"""IBM Spyre Compile-Only & Layer Statistics Probe (NO Inference / NO Dataset Execution).

Features:
  - Process-isolated compilation (`subprocess`): Each model & micro-operator compiles in its own
    child Python process so C++ compiler signals (`SIGABRT` / `SIGSEGV` in `libdeeprt` / `libflex`)
    are cleanly captured with exact `DtException` / `what()` diagnostics without aborting the sweep.
  - Strictly Compile & Layer Statistics ONLY: Captures FX & TorchDynamo ATen operator histograms,
    subgraph counts, graph breaks, compile duration, and Spyre hardware compiler constraints.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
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


def extract_compiler_diagnostics(stderr_stdout: str, since_ts: float) -> list[str]:
    """Extract crisp `DtException` / `what()` / `Signal` lines from child output & `/tmp/spyre-ffdc-*`."""
    findings: list[str] = []
    key_re = re.compile(
        r"(DtException:.*|what\(\):.*|Signal Received:.*|KeyError:.*|RuntimeError:.*|ValueError:.*|IndexError:.*|AIU_.*)",
        re.IGNORECASE,
    )
    for line in stderr_stdout.splitlines():
        s = line.strip()
        if s and key_re.search(s) and "Saving sendnn-graph" not in s:
            if s not in findings:
                findings.append(s[:240])
    if findings:
        return findings[:8]

    pattern_re = re.compile(r"(DtException|what\(\)|ERRR|Unsupported|not supported)", re.IGNORECASE)
    for path_str in sorted(glob.glob("/tmp/spyre-ffdc-*")):
        p = Path(path_str)
        try:
            if p.stat().st_mtime < since_ts - 1.0:
                continue
            files = [p] if p.is_file() else sorted(p.rglob("*"))
            for fp in files[:15]:
                if not fp.is_file() or fp.stat().st_size > 4 * 1024 * 1024:
                    continue
                for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                    if pattern_re.search(line):
                        findings.append(f"{fp.name}: {line.strip()[:220]}")
                        if len(findings) >= 8:
                            return findings
        except Exception:
            continue
    return findings


def analyze_fx_and_dynamo(model: nn.Module, input_shape: list[int]) -> dict[str, Any]:
    """Capture FX & TorchDynamo layer statistics on `meta` tensor without executing compute."""
    x_meta = torch.empty(tuple(input_shape), dtype=torch.float16, device="meta")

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


def build_micro_op_probes() -> dict[str, tuple[nn.Module, list[int]]]:
    """17 isolated Vision micro-modules to build exact Spyre `torch_sendnn` Operator Matrix."""

    class OpWrap(nn.Module):
        def __init__(self, fn, buffers: dict[str, torch.Tensor] | None = None):
            super().__init__()
            self._fn = fn
            for k, v in (buffers or {}).items():
                self.register_buffer(k, v)

        def forward(self, x):
            return self._fn(self, x)

    probes = [
        ("Conv2d_3x3", OpWrap(lambda s, x: F.conv2d(x, s.w, s.b, stride=1, padding=1),
                              {"w": torch.full((32, 16, 3, 3), 0.01, dtype=torch.float16), "b": torch.zeros((32,), dtype=torch.float16)}), [1, 16, 64, 64]),
        ("Conv2d_Depthwise", OpWrap(lambda s, x: F.conv2d(x, s.w, s.b, stride=1, padding=1, groups=16),
                                    {"w": torch.full((16, 1, 3, 3), 0.01, dtype=torch.float16), "b": torch.zeros((16,), dtype=torch.float16)}), [1, 16, 64, 64]),
        ("Linear_Gemm", OpWrap(lambda s, x: F.linear(x, s.w, s.b),
                               {"w": torch.full((256, 128), 0.01, dtype=torch.float16), "b": torch.zeros((256,), dtype=torch.float16)}), [1, 64, 128]),
        ("BMM_3D_Attention", OpWrap(lambda s, x: torch.bmm(x, x.permute(0, 2, 1))), [6, 128, 64]),
        ("MatMul_4D_Attention", OpWrap(lambda s, x: torch.matmul(x, x.permute(0, 1, 3, 2))), [1, 6, 128, 64]),
        ("LayerNorm", OpWrap(lambda s, x: F.layer_norm(x, (256,), s.w, s.b, 1e-5),
                             {"w": torch.ones((256,), dtype=torch.float16), "b": torch.zeros((256,), dtype=torch.float16)}), [1, 128, 256]),
        ("PRelu_Decomposed_ReLU", OpWrap(lambda s, x: F.relu(x) - s.w * F.relu(-x),
                                         {"w": torch.full((1, 16, 1, 1), 0.25, dtype=torch.float16)}), [1, 16, 64, 64]),
        ("PRelu_Native_ATen", OpWrap(lambda s, x: F.prelu(x, s.w),
                                     {"w": torch.full((16,), 0.25, dtype=torch.float16)}), [1, 16, 64, 64]),
        ("ReLU", OpWrap(lambda s, x: F.relu(x)), [1, 16, 64, 64]),
        ("SiLU_YOLO", OpWrap(lambda s, x: x * torch.sigmoid(x)), [1, 16, 64, 64]),
        ("GELU_Erf_DETR", OpWrap(lambda s, x: 0.5 * x * (1.0 + torch.erf(x * 0.70710678))), [1, 128, 256]),
        ("Softmax_3D", OpWrap(lambda s, x: F.softmax(x, dim=-1)), [6, 128, 128]),
        ("MaxPool2d", OpWrap(lambda s, x: F.max_pool2d(x, kernel_size=5, stride=1, padding=2)), [1, 16, 64, 64]),
        ("AvgPool2d", OpWrap(lambda s, x: F.avg_pool2d(x, kernel_size=2, stride=2, padding=0)), [1, 16, 64, 64]),
        ("Interpolate_Nearest_Scale2x", OpWrap(lambda s, x: F.interpolate(x, scale_factor=(2.0, 2.0), mode="nearest")), [1, 16, 32, 32]),
        ("TopK_QuerySelect", OpWrap(lambda s, x: torch.topk(x, k=300, dim=-1).values), [1, 1296]),
        ("GridSample_Bilinear_DeformAttn", OpWrap(lambda s, x: F.grid_sample(x, s.g, mode="bilinear", padding_mode="zeros", align_corners=False),
                                                  {"g": torch.zeros((1, 300, 4, 2), dtype=torch.float16)}), [1, 32, 40, 40]),
    ]
    return {name: (mod, shape) for name, mod, shape in probes}


def build_attention_probes() -> dict[str, tuple[nn.Module, list[int]]]:
    """Attention rewrites for the failing Q@K^T (BMM_3D / MatMul_4D). Each takes one input x and
    derives Q/K/V from it, so the shapes match the baseline failing probes ([6,128,64] / [1,6,128,64])."""

    class Wrap(nn.Module):
        def __init__(self, fn, buffers: dict[str, torch.Tensor] | None = None):
            super().__init__()
            self._fn = fn
            for k, v in (buffers or {}).items():
                self.register_buffer(k, v)

        def forward(self, x):
            return self._fn(self, x)

    def w(o: int, i: int) -> torch.Tensor:
        return torch.full((o, i), 0.01, dtype=torch.float16)

    D = 64
    scale = D ** -0.5
    proj = {"wq": w(D, D), "wk": w(D, D), "wv": w(D, D)}

    def qkv(s, x):
        return F.linear(x, s.wq), F.linear(x, s.wk), F.linear(x, s.wv)

    def manual_attn(s, x):
        q, k, v = qkv(s, x)
        return torch.bmm(F.softmax(torch.bmm(q, k.transpose(1, 2)) * scale, dim=-1), v)

    probes = [
        # --- single-op variants of Q @ K^T (compare against failing BMM_3D_Attention) ---
        ("Attn_SDPA_3D", Wrap(lambda s, x: F.scaled_dot_product_attention(x, x, x)), [6, 128, 64]),
        ("Attn_SDPA_4D", Wrap(lambda s, x: F.scaled_dot_product_attention(x, x, x)), [1, 6, 128, 64]),
        ("Attn_BMM_KtContiguous", Wrap(lambda s, x: torch.bmm(x, x.permute(0, 2, 1).contiguous())), [6, 128, 64]),
        ("Attn_BMM_TransposeMethod", Wrap(lambda s, x: torch.bmm(x, x.transpose(1, 2))), [6, 128, 64]),
        ("Attn_BMM_ReshapeNoPermute", Wrap(lambda s, x: torch.bmm(x, x.reshape(6, 64, 128))), [6, 128, 64]),
        ("Attn_BMM_DistinctQK", Wrap(lambda s, x: torch.bmm(F.linear(x, s.wq), F.linear(x, s.wk).transpose(1, 2)),
                                     {"wq": w(D, D), "wk": w(D, D)}), [6, 128, 64]),
        ("Attn_Einsum_QK", Wrap(lambda s, x: torch.einsum("bqd,bkd->bqk", x, x)), [6, 128, 64]),
        ("Attn_PerHead_2D", Wrap(lambda s, x: torch.stack([x[i] @ x[i].t().contiguous() for i in range(6)], dim=0)), [6, 128, 64]),
        ("Attn_MulSum_NoMatmul", Wrap(lambda s, x: (x.unsqueeze(2) * x.unsqueeze(1)).sum(dim=-1)), [6, 32, 64]),
        # --- full attention blocks (QKV projections + softmax + @V) ---
        ("AttnBlock_Manual_3D", Wrap(manual_attn, proj), [6, 128, 64]),
        ("AttnBlock_SDPA_3D", Wrap(lambda s, x: F.scaled_dot_product_attention(*qkv(s, x)), proj), [6, 128, 64]),
        ("AttnBlock_SDPA_4D", Wrap(lambda s, x: F.scaled_dot_product_attention(*qkv(s, x)), proj), [1, 6, 128, 64]),
        # --- second matmul (softmax(QK) @ V) alone: attn weights as activation x activation ---
        ("Attn_AV_BMM", Wrap(lambda s, x: torch.bmm(F.softmax(torch.bmm(x, x.transpose(1, 2)), dim=-1), x)), [6, 128, 64]),
    ]
    # --- round 2: einsum / per-head compiled OK for Q@K^T; test them in realistic attention (distinct Q,K,V) ---
    def einsum_attn(s, x):
        q, k, v = qkv(s, x)
        a = F.softmax(torch.einsum("bqd,bkd->bqk", q, k) * scale, dim=-1)
        return torch.einsum("bqk,bkd->bqd", a, v)

    def einsum_attn_4d(s, x):
        q, k, v = qkv(s, x)
        a = F.softmax(torch.einsum("bhqd,bhkd->bhqk", q, k) * scale, dim=-1)
        return torch.einsum("bhqk,bhkd->bhqd", a, v)

    def perhead_attn(s, x):
        q, k, v = qkv(s, x)
        outs = []
        for i in range(x.shape[0]):
            a = F.softmax((q[i] @ k[i].t().contiguous()) * scale, dim=-1)
            outs.append(a @ v[i])
        return torch.stack(outs, dim=0)

    probes += [
        ("R2_Einsum_DistinctQK", Wrap(lambda s, x: torch.einsum("bqd,bkd->bqk", F.linear(x, s.wq), F.linear(x, s.wk)),
                                      {"wq": w(D, D), "wk": w(D, D)}), [6, 128, 64]),
        ("R2_Einsum_AV", Wrap(lambda s, x: torch.einsum("bqk,bkd->bqd", F.softmax(torch.einsum("bqd,bkd->bqk", x, x), dim=-1), x)), [6, 128, 64]),
        ("R2_AttnBlock_Einsum_3D", Wrap(einsum_attn, proj), [6, 128, 64]),
        ("R2_AttnBlock_Einsum_4D", Wrap(einsum_attn_4d, proj), [1, 6, 128, 64]),
        ("R2_AttnBlock_Einsum_C2PSA", Wrap(einsum_attn, proj), [2, 400, 64]),
        ("R2_AttnBlock_PerHead", Wrap(perhead_attn, proj), [6, 128, 64]),
    ]
    # --- round 3: Q@K^T via einsum compiles, softmax@V does not. Isolate the second matmul. ---
    # Input x is [6,128,128] playing the role of attention weights A; V = x[..., :64].
    def av_ein(s, x):
        return torch.einsum("bqk,bkd->bqd", x, x[..., :64])

    def av_bmm(s, x):
        return torch.bmm(x, x[..., :64])

    def av_mulsum(s, x):
        return (x.unsqueeze(-1) * x[..., :64].unsqueeze(1)).sum(dim=2)

    def av_perhead(s, x):
        return torch.stack([x[i] @ x[i][:, :64] for i in range(x.shape[0])], dim=0)

    def av_vt(s, x):
        # (V^T @ A^T)^T : second operand transposed instead of the first
        return torch.einsum("bkd,bqk->bqd", x[..., :64], x)

    def qk_softmax(s, x):
        return F.softmax(torch.einsum("bqd,bkd->bqk", x, x) * scale, dim=-1)

    def mulsum_block(s, x):
        q, k, v = qkv(s, x)
        a = F.softmax((q.unsqueeze(2) * k.unsqueeze(1)).sum(dim=-1) * scale, dim=-1)
        return (a.unsqueeze(-1) * v.unsqueeze(1)).sum(dim=2)

    probes += [
        ("R3_AV_Einsum_Direct", Wrap(av_ein), [6, 128, 128]),
        ("R3_AV_BMM_Direct", Wrap(av_bmm), [6, 128, 128]),
        ("R3_AV_MulSum", Wrap(av_mulsum), [6, 128, 128]),
        ("R3_AV_PerHead_2D", Wrap(av_perhead), [6, 128, 128]),
        ("R3_AV_Einsum_VT", Wrap(av_vt), [6, 128, 128]),
        ("R3_AV_Einsum_WeightConst_Control", Wrap(lambda s, x: torch.einsum("bqk,kd->bqd", x, s.wv2), {"wv2": w(128, 64)}), [6, 128, 128]),
        ("R3_QK_Einsum_Softmax", Wrap(qk_softmax), [6, 128, 64]),
        ("R3_Softmax_Then_Linear_Control", Wrap(lambda s, x: F.linear(F.softmax(x, dim=-1), s.wl), {"wl": w(64, 128)}), [6, 128, 128]),
        ("R3_AttnBlock_MulSum_NoMatmul_64", Wrap(mulsum_block, proj), [6, 64, 64]),
        ("R3_AttnBlock_MulSum_NoMatmul_C2PSA", Wrap(mulsum_block, proj), [2, 400, 64]),
    ]
    # --- round 4: yolo11m C3k2 fails at torch.split(x,[64,64],dim=1) + add. Find a channel-split that compiles. ---
    def w4(o: int, i: int) -> torch.Tensor:
        return torch.full((o, i, 1, 1), 0.01, dtype=torch.float16)

    S = [1, 128, 160, 160]
    probes += [
        ("R4_Split_Add_Repro", Wrap(lambda s, x: (lambda p: p[0] + p[1])(torch.split(x, [64, 64], dim=1))), S),
        ("R4_Slice_Add", Wrap(lambda s, x: x[:, :64] + x[:, 64:]), S),
        ("R4_Narrow_Add", Wrap(lambda s, x: x.narrow(1, 0, 64) + x.narrow(1, 64, 64)), S),
        ("R4_Chunk_Add", Wrap(lambda s, x: (lambda p: p[0] + p[1])(torch.chunk(x, 2, dim=1))), S),
        ("R4_Slice_Contiguous_Add", Wrap(lambda s, x: x[:, :64].contiguous() + x[:, 64:].contiguous()), S),
        ("R4_Conv1x1_Select_Add", Wrap(lambda s, x: F.conv2d(x, s.wa) + F.conv2d(x, s.wb),
                                       {"wa": w4(64, 128), "wb": w4(64, 128)}), S),
        ("R4_Slice_Then_Conv", Wrap(lambda s, x: F.conv2d(x[:, 64:], s.wc), {"wc": w4(64, 64)}), S),
        ("R4_Cat3_Of_Slices", Wrap(lambda s, x: torch.cat([x[:, :64], x[:, 64:], x[:, 64:] * 2.0], dim=1)), S),
        ("R4_Cat2_Of_Convs", Wrap(lambda s, x: torch.cat([F.conv2d(x, s.wa), F.conv2d(x, s.wb)], dim=1),
                                  {"wa": w4(64, 128), "wb": w4(64, 128)}), S),
    ]
    return {name: (mod, shape) for name, mod, shape in probes}


def _worker_compile_in_process(model: nn.Module, input_shape: list[int], backend_name: str, result_file: Path) -> int:
    """Executed inside isolated child process so C++ SIGABRT/SIGSEGV cannot kill the parent sweep."""
    torch._dynamo.reset()
    try:
        import torch_sendnn  # noqa: F401
    except ImportError:
        pass

    available = torch._dynamo.list_backends()
    if backend_name not in available:
        payload = {
            "status": "SKIPPED_BACKEND_UNAVAILABLE",
            "requested_backend": backend_name,
            "available_backends": available,
        }
        result_file.write_text(json.dumps(payload), encoding="utf-8")
        return 0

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
    t_wall0 = time.perf_counter()
    try:
        compiled_model = torch.compile(model, backend=inspecting_backend, dynamic=False)
        with torch.no_grad():
            _ = compiled_model(x_dummy)
        wall_s = time.perf_counter() - t_wall0
        payload = {
            "status": "COMPILE_OK",
            "backend": backend_name,
            "input_shape": input_shape,
            "compile_wall_seconds": round(wall_s, 3),
            "backend_callback_seconds": round(backend_compile_s, 3),
            "subgraphs_compiled": len(subgraphs_sent),
            "subgraphs": subgraphs_sent,
        }
        result_file.write_text(json.dumps(payload), encoding="utf-8")
        return 0
    except Exception as exc:
        wall_s = time.perf_counter() - t_wall0
        payload = {
            "status": "COMPILE_FAILED",
            "backend": backend_name,
            "input_shape": input_shape,
            "compile_wall_seconds": round(wall_s, 3),
            "subgraphs_attempted": subgraphs_sent,
            "python_error": f"{type(exc).__name__}: {exc}",
        }
        result_file.write_text(json.dumps(payload), encoding="utf-8")
        return 0


def run_isolated_compile(
    kit_dir: Path,
    backend_name: str,
    input_shape: list[int],
    model_slug: str | None = None,
    micro_op_name: str | None = None,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Spawn a clean child process to compile 1 model or 1 micro-op safely."""
    tmp_json = Path(f"/tmp/spyre_probe_worker_{os.getpid()}_{int(time.time()*1000)}.json")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--kit-dir", str(kit_dir),
        "--backend", backend_name,
        "--worker-result", str(tmp_json),
        "--worker-shape", ",".join(str(d) for d in input_shape),
    ]
    if model_slug:
        cmd.extend(["--worker-model", model_slug])
    elif micro_op_name:
        cmd.extend(["--worker-micro-op", micro_op_name])

    since_ts = time.time()
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        wall_s = round(time.perf_counter() - t0, 3)
        combined_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        diags = extract_compiler_diagnostics(combined_out, since_ts)

        if tmp_json.exists():
            res = json.loads(tmp_json.read_text(encoding="utf-8"))
            tmp_json.unlink(missing_ok=True)
            if diags and res.get("status") != "COMPILE_OK":
                res["spyre_ffdc_diagnostics"] = diags
            return res

        # Child crashed via C++ signal (e.g. SIGSEGV -11 or SIGABRT -6) before writing JSON
        sig_note = f"exit_code={proc.returncode}"
        if proc.returncode < 0:
            sig_num = -proc.returncode
            try:
                sig_name = signal.Signals(sig_num).name
            except Exception:
                sig_name = f"SIG{sig_num}"
            sig_note = f"C++ Signal {sig_num} ({sig_name})"
        return {
            "status": "COMPILE_CRASHED",
            "backend": backend_name,
            "input_shape": input_shape,
            "compile_wall_seconds": wall_s,
            "python_error": sig_note,
            "spyre_ffdc_diagnostics": diags,
        }
    except subprocess.TimeoutExpired:
        tmp_json.unlink(missing_ok=True)
        return {
            "status": "COMPILE_TIMEOUT",
            "backend": backend_name,
            "input_shape": input_shape,
            "compile_wall_seconds": float(timeout_s),
            "python_error": f"TimeoutExpired after {timeout_s}s",
        }


def render_markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        "# Báo cáo Thống kê Layer & Kết quả Compile Probe trên IBM Spyre",
        "",
        f"- **Chế độ chạy:** `{report['mode']}` (Chỉ thống kê đồ thị & biên dịch cô lập tiến trình, **không chạy suy luận/benchmark**)",
        f"- **PyTorch:** `{report['pytorch_version']}` | **Kiến trúc máy:** `{report['machine']}`",
        f"- **COMPILATION_MODE:** `{report['env'].get('COMPILATION_MODE', 'unset')}` | **Card PCIe:** `{report['env'].get('AIU_WORLD_RANK_0', 'unset')}`",
        "",
        "## 1. Bảng tổng hợp 9 Gói Model Vision AI",
        "",
        "| Model (`slug`) | Nhóm bài toán | Input Shape (FP16) | Số Layer | FX / Dynamo Ops | Breaks | GFLOPs (B=1) | Trọng số FP16 | Vừa 64MB L3? | Kết quả Compile trên Spyre |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for m in report["models"]:
        fa = m["fx_audit_b1"]
        comp_list = m.get("compile_results", [])
        if not comp_list:
            comp_str = "Chưa gọi sendnn (fx-audit)"
        else:
            parts = []
            for c in comp_list:
                st = c["status"]
                if st == "SKIPPED_STATIC_B1_EXPORT":
                    continue
                diag = ""
                if st != "COMPILE_OK":
                    dlist = c.get("spyre_ffdc_diagnostics") or []
                    err = dlist[0] if dlist else c.get("python_error", "")
                    diag = f" `{err[:70]}`" if err else ""
                parts.append(f"B={c['batch']}: **{st}** ({c.get('compile_wall_seconds', '-')}s){diag}")
            comp_str = "<br>".join(parts)
        l3_ok = "Có" if m["fits_spyre_64mb_l3_scratchpad"] else "Không (LPDDR5)"
        lines.append(
            f"| `{m['slug']}` | {m['group']} | `{fa['input_shape']}` | {m['emitted_layer_count']} | "
            f"{fa['fx_total_ops']} / {fa['dynamo_captured_ops']} | {fa['dynamo_graph_breaks']} | "
            f"{m['total_gflops_b1']:.2f} | {m['weight_fp16_mb']:.2f} MB | {l3_ok} | {comp_str} |"
        )

    if report.get("micro_op_matrix"):
        lines.extend([
            "",
            "## 2. Ma trận Tương thích 17 Toán tử Thị giác trên IBM Spyre (`torch_sendnn`)",
            "",
            "| Toán tử Vision | Input Shape (FP16) | Trạng thái `sendnn` | Thời gian biên dịch (s) | Chẩn đoán C++ DeepRT / Ghi chú |",
            "|---|---|---|---:|---|",
        ])
        for row in report["micro_op_matrix"]:
            if row["status"] == "COMPILE_OK":
                note = "Hỗ trợ phần cứng Spyre (100% Native)"
            else:
                dlist = row.get("spyre_ffdc_diagnostics") or []
                note = " | ".join(dlist[:2]) if dlist else row.get("python_error", "Failed")
            lines.append(
                f"| `{row['op_name']}` | `{row['input_shape']}` | **{row['status']}** | "
                f"{row.get('compile_wall_seconds', '-')} | {note[:160]} |"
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
    ap.add_argument("--probe-ops", action="store_true", help="Also compile 17 isolated Vision micro-operators")
    ap.add_argument("--probe-attention", action="store_true",
                    help="Compile attention rewrite variants (SDPA/einsum/per-head/..., incl. round-2 realistic blocks) and exit unless --models is given")
    ap.add_argument("--attn-filter", default=None,
                    help="With --probe-attention: only run probes whose name contains this text (e.g. R3_)")
    ap.add_argument("--output-dir", default="compile_probe_results", help="Directory to write JSON + Markdown report")
    # Internal worker flags for process-isolated compilation
    ap.add_argument("--worker-model", help=argparse.SUPPRESS)
    ap.add_argument("--worker-micro-op", help=argparse.SUPPRESS)
    ap.add_argument("--worker-shape", help=argparse.SUPPRESS)
    ap.add_argument("--worker-result", help=argparse.SUPPRESS)
    args = ap.parse_args()

    kit_dir = Path(args.kit_dir).resolve()
    models_root = kit_dir / "models"
    if not models_root.exists():
        alt = kit_dir.parent / "dist" / "spyre_compile_kit" / "models"
        if alt.exists():
            kit_dir = alt.parent
            models_root = alt

    # Isolated child worker entry point
    if args.worker_result:
        shape = [int(x) for x in args.worker_shape.split(",")]
        res_path = Path(args.worker_result)
        if args.worker_model:
            mod, _ = load_kit_module(models_root / args.worker_model, device="cpu", load_weights=True)
            raise SystemExit(_worker_compile_in_process(mod, shape, args.backend, res_path))
        if args.worker_micro_op:
            probes = {**build_micro_op_probes(), **build_attention_probes()}
            mod, _ = probes[args.worker_micro_op]
            mod.eval()
            raise SystemExit(_worker_compile_in_process(mod, shape, args.backend, res_path))

    if not models_root.exists():
        raise FileNotFoundError(f"Cannot locate `models/` directory under {kit_dir}")

    index_data = json.loads((kit_dir / "kit_index.json").read_text(encoding="utf-8"))
    selected_slugs = set(args.models) if args.models else {m["slug"] for m in index_data["models"]}

    report: dict[str, Any] = {
        "mode": args.mode,
        "pytorch_version": torch.__version__,
        "machine": os.uname().machine,
        "env": {
            k: os.environ.get(k)
            for k in ("AIU_WORLD_RANK_0", "SENLIB_DEVEL_CONFIG_FILE", "COMPILATION_MODE", "TORCH_DEVICE_BACKEND_AUTOLOAD")
            if os.environ.get(k) is not None
        },
        "models": [],
        "micro_op_matrix": [],
    }

    if args.probe_ops and args.mode == "sendnn-compile":
        probes = build_micro_op_probes()
        print(f"[1/2] Compiling {len(probes)} isolated Vision micro-operators on backend={args.backend!r} (subprocess-isolated)...")
        for op_name, (_, shape) in probes.items():
            res = run_isolated_compile(kit_dir, args.backend, shape, micro_op_name=op_name)
            res["op_name"] = op_name
            report["micro_op_matrix"].append(res)
            diag_preview = ""
            if res["status"] != "COMPILE_OK":
                dlist = res.get("spyre_ffdc_diagnostics") or []
                diag_preview = f" -> {dlist[0] if dlist else res.get('python_error', '')}"
            print(f"  {op_name:32s}: {res['status']:16s} ({res.get('compile_wall_seconds', '-')} s){diag_preview[:120]}")
        print("")

    if args.probe_attention and args.mode == "sendnn-compile":
        aprobes = build_attention_probes()
        if args.attn_filter:
            aprobes = {k: v for k, v in aprobes.items() if args.attn_filter in k}
        print(f"[attn] Compiling {len(aprobes)} attention variants on backend={args.backend!r} (subprocess-isolated)...")
        for op_name, (_, shape) in aprobes.items():
            res = run_isolated_compile(kit_dir, args.backend, shape, micro_op_name=op_name)
            res["op_name"] = op_name
            report["micro_op_matrix"].append(res)
            diag_preview = ""
            if res["status"] != "COMPILE_OK":
                dlist = res.get("spyre_ffdc_diagnostics") or []
                diag_preview = f" -> {dlist[0] if dlist else res.get('python_error', '')}"
            print(f"  {op_name:32s}: {res['status']:16s} ({res.get('compile_wall_seconds', '-')} s){diag_preview[:120]}")
        print("")
        if not args.models:
            selected_slugs = set()

    print(f"[2/2] Auditing & compiling target Vision models (mode={args.mode})...")
    for item in index_data["models"]:
        slug = item["slug"]
        if slug not in selected_slugs:
            continue
        mdir = models_root / slug
        print(f"[{args.mode}] Analyzing `{slug}` ({item['group']})...")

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
            for b in args.batch_sizes:
                if b not in supported_batches:
                    compile_results.append({
                        "batch": b,
                        "status": "SKIPPED_STATIC_B1_EXPORT",
                        "note": f"Source ONNX has hardcoded batch=1 shapes; supported={sorted(supported_batches)}",
                    })
                    continue
                b_shape = [b] + base_shape[1:]
                print(f"  -> Compiling `{slug}` (isolated process, backend={args.backend!r}, shape={b_shape})...")
                res = run_isolated_compile(kit_dir, args.backend, b_shape, model_slug=slug)
                res["batch"] = b
                compile_results.append(res)
                print(f"     Result: {res['status']} ({res.get('compile_wall_seconds', '-')} s)")
                if res["status"] != "COMPILE_OK":
                    dlist = res.get("spyre_ffdc_diagnostics") or []
                    err_msg = dlist[0] if dlist else res.get("python_error", "")
                    if err_msg:
                        print(f"     Reason: {err_msg[:200]}")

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
