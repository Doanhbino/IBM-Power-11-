#!/usr/bin/env python3
"""CPU cost of the RT-DETRv2-R18 decoder (decoder_cut.onnx: enc heads, TopK, 3 deformable-attention layers, GridSample).

The decoder stays on the CPU in the RT-DETR pipeline (encoder runs on Spyre), so its cost per frame decides how many cameras a
server can feed. Needs only numpy + onnxruntime (run it with an ONNX Runtime env on the HOST, no Spyre needed).

  python3 bench_rtdetr_decoder.py --threads 1 --procs 1 2 4 8 16 --seconds 15

Reports ms/frame (p50/p95) per process count and `core_per_camera_at_5fps` = ms/frame * 5 / 1000 for ONE thread (what each
camera costs if every frame is decoded). Inputs are random encoder-shaped tensors: timing is valid (op cost does not depend on values
except TopK ties), detections are meaningless.
"""
from __future__ import annotations

import argparse, json, multiprocessing as mp, os, statistics, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def worker(path, threads, seconds, seed, q, go):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed)
    feeds = {i.name: rng.standard_normal([d if isinstance(d, int) else 1 for d in i.shape]).astype(np.float32) * 0.5 for i in s.get_inputs()}
    for _ in range(3):
        s.run(None, feeds)
    go.wait()
    t_end = time.time() + seconds
    lat = []
    while time.time() < t_end:
        t0 = time.perf_counter(); s.run(None, feeds); lat.append((time.perf_counter() - t0) * 1000)
    q.put(lat)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(HERE / "models/rtdetrv2_r18_enc3/decoder_cut.onnx"))
    ap.add_argument("--threads", type=int, default=1, help="ORT intra-op threads per process")
    ap.add_argument("--procs", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--out", default="results_run/bench_rtdetr_decoder.json")
    a = ap.parse_args()
    import onnxruntime as ort
    ctx = mp.get_context("spawn")
    rep = {"onnxruntime": ort.__version__, "model": a.model, "threads_per_proc": a.threads, "logical_cpus": os.cpu_count(), "runs": {}}
    for n in a.procs:
        q, go = ctx.Queue(), ctx.Event()
        ps = [ctx.Process(target=worker, args=(a.model, a.threads, a.seconds, i, q, go)) for i in range(n)]
        for p in ps:
            p.start()
        time.sleep(3 + 0.3 * n); go.set()
        lats = [q.get(timeout=a.seconds + 120) for _ in ps]
        for p in ps:
            p.join()
        lat = sorted(x for l in lats for x in l)
        p50 = statistics.median(lat)
        fps = len(lat) / a.seconds
        rep["runs"][str(n)] = {"frames_per_s_total": round(fps, 1), "ms_p50": round(p50, 1), "ms_p95": round(lat[int(0.95 * (len(lat) - 1))], 1),
                               "core_per_camera_at_5fps": round(p50 * 5 / 1000 * a.threads, 3),
                               "cameras_fed_at_5fps": int(fps // 5)}
        print(f"procs={n:3d} thr={a.threads}: {fps:7.1f} fps total, p50 {p50:6.1f} ms, p95 {rep['runs'][str(n)]['ms_p95']} ms "
              f"-> {rep['runs'][str(n)]['cores_per_camera_at_5fps' if False else 'core_per_camera_at_5fps']} core/camera@5fps, feeds {int(fps//5)} cameras", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2) + "\n")
    print("saved", a.out)


if __name__ == "__main__":
    main()
