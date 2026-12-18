#!/usr/bin/env python3
"""Run the plate OCR (plate_reg_v5, Attention OCR) on a Spyre card, run inside the vllm-spyre container.

--mode enc   : CNN encoder (plate_ocr_v5_enc) on Spyre, 13-step attention decoder on CPU (torch FP32).
--mode core  : whole graph (plate_ocr_v5_core, incl. Tanh/ArgMax/OneHot) on Spyre; may fail to compile.
--mode dec   : decoder only (plate_ocr_v5_dec) on Spyre, encoder on CPU.
--mode cpu   : everything on CPU (Power11 baseline, no Spyre needed).

Preprocess on CPU, same as the ONNX graph: uint8 NHWC [1,64,80,3] -> bilinear 200x200 (half_pixel)
-> BGR flip -> /255 -> -0.5 -> *2.5 -> NCHW. Parity is checked against CPU FP32 of the same graph.
Single run, batch 1, random image unless --image is given; compile OK is not accuracy.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_kit_model(kit: Path, slug: str):
    mdir = kit / "models" / slug
    w = mdir / "weights_fp16.pt"
    if not w.is_file():
        raise SystemExit(f"weights not found: {w} (scp it next to model.py; *.pt is not in git)")
    spec = importlib.util.spec_from_file_location(f"spyre_gen_{slug}", str(mdir / "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_model(weights_path=w, device="cpu").eval()


def preprocess(torch, img_u8: np.ndarray):
    x = torch.from_numpy(img_u8).permute(0, 3, 1, 2).float()
    x = torch.nn.functional.interpolate(x, size=(200, 200), mode="bilinear", align_corners=False)
    return ((x[:, [2, 1, 0]] / 255.0) - 0.5) * 2.5


def load_plate(path: str | None) -> np.ndarray:
    if path:
        from PIL import Image
        im = Image.open(path).convert("RGB").resize((80, 64))
        return np.asarray(im, dtype=np.uint8)[None]
    return np.random.default_rng(0).integers(0, 255, (1, 64, 80, 3), dtype=np.uint8)


def pct(v, p):
    return float(np.percentile(np.asarray(v), p))


def timed(fn, iters):
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return ts


def stats(ts):
    return {"p50_ms": round(statistics.median(ts), 3), "p95_ms": round(pct(ts, 95), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["enc", "core", "dec", "cpu"], default="enc")
    ap.add_argument("--kit-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--backend", default="sendnn")
    ap.add_argument("--image", default=None, help="cropped plate image (any size, resized to 80x64)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default="results_run/plate_run.json")
    ap.add_argument("--threads", type=int, default=16, help="torch CPU threads (default 16; 512 oversubscribes)")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(a.threads)
    if a.mode != "cpu" and a.backend == "sendnn":
        try:
            import torch_sendnn  # noqa: F401
        except ImportError:
            print("WARNING: torch_sendnn not importable")
    kit = Path(a.kit_dir)
    img = load_plate(a.image)
    x32 = preprocess(torch, img)
    rep: dict = {"mode": a.mode, "backend": a.backend, "image": a.image or "random uint8 seed 0"}

    ref_core = load_kit_model(kit, "plate_ocr_v5_core").float()
    with torch.no_grad():
        rc, rs, rsm = ref_core(x32)
    ref_cls = rc.reshape(-1).numpy().astype(int)
    rep["cpu_fp32_classes"] = ref_cls.tolist()

    t = timed(lambda: ref_core(x32), max(5, a.iters // 5))
    rep["cpu_fp32_full_pipeline"] = stats(t)
    rep["cpu_torch_threads"] = torch.get_num_threads()
    t = timed(lambda: preprocess(torch, img), 20)
    rep["cpu_preprocess"] = stats(t)

    if a.mode == "cpu":
        pass
    elif a.mode in ("enc", "dec"):
        enc = load_kit_model(kit, "plate_ocr_v5_enc")
        dec = load_kit_model(kit, "plate_ocr_v5_dec")
        dev, cpu_part = (enc, dec.float()) if a.mode == "enc" else (dec, enc.float())
        torch._dynamo.reset()
        comp = torch.compile(dev, backend=a.backend, dynamic=False)
        x16 = x32.half()
        e32 = None
        if a.mode == "dec":
            with torch.no_grad():
                e32 = [o.half() for o in cpu_part(x32)]

        def dev_run():
            with torch.no_grad():
                o = comp(x16) if a.mode == "enc" else comp(*e32)
            return [v.detach().to("cpu").float() for v in o]

        t0 = time.perf_counter()
        outs = dev_run()
        rep["compile_plus_first_run_s"] = round(time.perf_counter() - t0, 3)
        for _ in range(a.warmup):
            dev_run()

        def full():
            o = dev_run()
            with torch.no_grad():
                return cpu_part(*o) if a.mode == "enc" else outs

        ts_dev = timed(dev_run, a.iters)
        rep["spyre_part_incl_copy"] = stats(ts_dev)
        if a.mode == "enc":
            ts_cpu = timed(lambda: cpu_part(*outs), a.iters)
            rep["cpu_decoder_fp32"] = stats(ts_cpu)
            by_thr = {}
            for nt in (1, 2, 4, 8, 16):
                torch.set_num_threads(nt)
                by_thr[str(nt)] = stats(timed(lambda: cpu_part(*outs), max(10, a.iters // 2)))
            torch.set_num_threads(a.threads)
            rep["cpu_decoder_fp32_by_threads"] = by_thr
            cl, sc, sm = cpu_part(*outs)
            e_ref = load_kit_model(kit, "plate_ocr_v5_enc").float()
            with torch.no_grad():
                er = e_ref(x32)
            rep["encoder_cosine"] = [float(torch.nn.functional.cosine_similarity(o.flatten(), r.flatten(), dim=0)) for o, r in zip(outs, er)]
        else:
            cl, sc, sm = dev_run()
            cl = cl.long()
        got = cl.reshape(-1).numpy().astype(int)
        rep["hybrid_classes"] = got.tolist()
        rep["classes_equal_cpu_fp32"] = bool((got == ref_cls).all())
        rep["softmax_max_abs_diff"] = float((sm.float() - rsm).abs().max())
    else:  # core
        core = load_kit_model(kit, "plate_ocr_v5_core")
        torch._dynamo.reset()
        comp = torch.compile(core, backend=a.backend, dynamic=False)
        x16 = x32.half()

        def run():
            with torch.no_grad():
                o = comp(x16)
            return [v.detach().to("cpu") for v in o]

        t0 = time.perf_counter()
        o = run()
        rep["compile_plus_first_run_s"] = round(time.perf_counter() - t0, 3)
        for _ in range(a.warmup):
            run()
        rep["spyre_full_incl_copy"] = stats(timed(run, a.iters))
        got = o[0].reshape(-1).numpy().astype(int)
        rep["spyre_classes"] = got.tolist()
        rep["classes_equal_cpu_fp32"] = bool((got == ref_cls).all())
        rep["softmax_max_abs_diff"] = float((o[2].float() - rsm).abs().max())

    print(json.dumps(rep, indent=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
