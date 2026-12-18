#!/usr/bin/env python3
"""Find which layer of plate_ocr_v5_enc goes wrong on Spyre: cut the graph after each node,
compile+run on the card, report cosine/max-abs vs CPU FP32 of the same tensor. Run inside the container."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spyre_run_plate import load_kit_model, load_plate, preprocess  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default="plate_ocr_v5_enc")
    ap.add_argument("--backend", default="sendnn")
    ap.add_argument("--ops", nargs="*", default=None, help="only cut after these op types (default all)")
    ap.add_argument("--first-only", action="store_true", help="only the first node of each op type")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=10**9)
    ap.add_argument("--out", default="results_run/plate_bisect.json")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(16)
    if a.backend == "sendnn":
        import torch_sendnn  # noqa: F401
    kit = Path(__file__).resolve().parent
    x32 = preprocess(torch, load_plate(None))
    if a.slug.endswith("_dec"):  # decoder inputs = encoder outputs (computed on CPU)
        with torch.no_grad():
            ins32 = [t.float() for t in load_kit_model(kit, "plate_ocr_v5_enc").float()(x32)]
    else:
        ins32 = [x32]
    full_out = None
    rows = []
    n_nodes = len(load_kit_model(kit, a.slug).nodes)
    seen = set()
    for i in range(a.start, min(n_nodes, a.stop)):
        ref = load_kit_model(kit, a.slug).float()
        node = ref.nodes[i]
        if a.ops and node["op"] not in a.ops:
            continue
        if a.first_only:
            if node["op"] in seen:
                continue
            seen.add(node["op"])
        name = node["out"][0]
        ref.output_names = [name]
        with torch.no_grad():
            r = ref(*ins32)[0].float()
        m = load_kit_model(kit, a.slug)
        m.output_names = [name]
        torch._dynamo.reset()
        comp = torch.compile(m, backend=a.backend, dynamic=False)
        row = {"idx": i, "op": node["op"], "attrs": node["attrs"], "shape": list(r.shape)}
        try:
            t0 = time.perf_counter()
            with torch.no_grad():
                o = comp(*[t.half() for t in ins32])[0].detach().cpu().float()
            row["s"] = round(time.perf_counter() - t0, 1)
            row["cos"] = round(float(torch.nn.functional.cosine_similarity(o.flatten(), r.flatten(), dim=0)), 5)
            row["maxabs"] = round(float((o - r).abs().max()), 4)
            row["ref_absmax"] = round(float(r.abs().max()), 3)
        except Exception as e:  # noqa: BLE001
            row["error"] = str(e)[:120]
        rows.append(row)
        print(json.dumps({k: row[k] for k in row if k != "attrs"}), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
