#!/usr/bin/env python3
"""Binary-search the first node at which a kit ONNX-graph model stops compiling on Spyre.
Each trial compiles the prefix graph [0..i] in a child process (the compiler aborts the whole process on failure).
Reports the first failing node (op, attrs, shapes) plus the DtException line, and cosine of the last good prefix vs CPU FP32.
Run inside the vllm-spyre container with the card env sourced.
  python3 spyre_bisect_graph.py --slug rtdetrv2_r18_enc3"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def child(a) -> None:
    sys.path.insert(0, str(HERE))
    import numpy as np, torch
    torch.set_num_threads(8)
    import torch_sendnn  # noqa: F401
    import onnx_torch
    md = HERE / "models" / a.slug
    x32 = torch.from_numpy(np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32))
    ref = onnx_torch.load_graph(md, "cpu", md / "weights_fp16.pt").float().eval()
    m = onnx_torch.load_graph(md, "cpu", md / "weights_fp16.pt").eval()
    for mm in (ref, m):
        mm.nodes = mm.nodes[: a.child + 1]; mm.output_names = [mm.nodes[-1]["out"][0]]
    with torch.no_grad():
        r = ref(x32)[0].float()
        comp = torch.compile(m, backend="sendnn", dynamic=False)
        o = comp(x32.half())[0].detach().cpu().float()
    cos = float(torch.nn.functional.cosine_similarity(o.flatten(), r.flatten(), dim=0))
    print("RESULT " + json.dumps({"cos": round(cos, 5), "maxabs": round(float((o - r).abs().max()), 4), "ref_absmax": round(float(r.abs().max()), 3)}))


def trial(a, i):
    wd = tempfile.mkdtemp(prefix="bisect_")
    p = subprocess.run([sys.executable, str(HERE / "spyre_bisect_graph.py"), "--slug", a.slug, "--child", str(i)],
                       cwd=wd, capture_output=True, text=True)
    out = p.stdout + p.stderr
    res = [l for l in out.splitlines() if l.startswith("RESULT ")]
    dt = [l.strip() for l in out.splitlines() if "DtException:" in l][:1]
    return (json.loads(res[0][7:]) if p.returncode == 0 and res else None), dt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", default="rtdetrv2_r18_enc3")
    ap.add_argument("--child", type=int, default=None)
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=None)
    ap.add_argument("--scan", action="store_true", help="try every node in [lo,hi] (compile + cosine) instead of bisecting")
    a = ap.parse_args()
    if a.child is not None:
        return child(a)
    sys.path.insert(0, str(HERE))
    import onnx_torch
    md = HERE / "models" / a.slug
    nodes = onnx_torch.load_graph(md, "cpu", md / "weights_fp16.pt").nodes
    if a.scan:
        for i in range(a.lo, (a.hi if a.hi is not None else len(nodes) - 1) + 1):
            res, dt = trial(a, i)
            print(f"node {i} {nodes[i]['op']}: {'OK ' + json.dumps(res) if res else 'FAIL ' + str(dt)}", flush=True)
        return
    lo, hi = a.lo, (a.hi if a.hi is not None else len(nodes) - 1)
    res, dt = trial(a, hi)
    if res is not None:
        print(f"full graph compiles: {res}"); return
    print(f"full graph fails ({dt}); bisecting over {hi - lo + 1} nodes", flush=True)
    good = None
    while lo < hi:
        mid = (lo + hi) // 2
        t0 = time.time(); res, dt = trial(a, mid)
        print(f"prefix to node {mid} ({nodes[mid]['op']}): {'OK ' + json.dumps(res) if res else 'FAIL ' + str(dt)}  [{time.time()-t0:.0f}s]", flush=True)
        if res is not None:
            lo, good = mid + 1, (mid, res)
        else:
            hi = mid
    n = nodes[lo]
    print("FIRST FAILING NODE:", json.dumps({"idx": lo, "op": n["op"], "attrs": n["attrs"], "in": n["in"], "out": n["out"]}))
    print("last good prefix:", good)


if __name__ == "__main__":
    main()
