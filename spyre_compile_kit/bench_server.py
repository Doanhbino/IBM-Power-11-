#!/usr/bin/env python3
"""Server-level performance benchmark: how many cameras does ONE server (CPU + N Spyre cards) sustain within the SLA?

Pipeline per simulated camera (all real work, nothing faked except the video source being a looping file):
  ffmpeg decode (real-time paced, H.264/H.265, full resolution) -> fps filter (AI rate) -> scale+letterbox 640x640 (ffmpeg)
  -> shared-memory ring of the target card (frame DROPPED if the ring is full: overload behaviour)
  -> card worker: uint8->fp16 CHW, yolo11m on Spyre (forward + copy), CPU DFL/anchor decode + NMS  [--extra-cpu-ms emulates tracking etc.]
Cameras are spread round-robin over the cards; one worker process per card.

Metrics per step (N cameras): capture fps (decoder keeping real time?), processed fps, queue drops, end-to-end latency
p50/p95/p99 and per-stage medians, per-card fps + busy %, CPU (total, per NUMA node, per process group: ffmpeg / camera feeders /
card workers), RAM, and PASS/FAIL against the SLA. `--sweep 8 16 24 32` runs several camera counts without recompiling.

Latency = from the moment a decoded+resized frame is available to the moment its detections are ready (camera network /
RTSP jitter and tracking/business logic are NOT included, unless --extra-cpu-ms).

Run inside the vllm-spyre container (needs ffmpeg there for real decode; else `--source frames DIR` = preloaded frames, decode cost NOT measured):
  python3 bench_server.py --video /workspace/spyre_compile_kit/cam.mp4 --cards 8 --sweep 16 32 48 --fps 5 --seconds 40
  python3 bench_server.py --mock-device-ms 16 --cards 2 --video cam.mp4 --sweep 4   # no Spyre/torch: plumbing + decode cost only

Full pipeline (--aux): plate detector / plate OCR / face detector (SCRFD) / face embedding (aroface) each get ONE card, taken out of
--cards (detection runs on the remaining cards). A per-camera IoU tracker on the real detections decides how many plate / face jobs
each frame creates (cascade, see bench_aux.py for what is real and what is synthetic). PASS = all cameras ok AND all aux stages ok.
  python3 bench_server.py --video sub.mp4 --detector rtdetr --dec-procs 16 --decoder-onnx decoder_cut_q300_r.onnx \
      --aux plate ocr face aroface --face-cams-frac 0.25 --sweep 8 10 12
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue as pyqueue
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time
from multiprocessing import shared_memory
from pathlib import Path

# Optional extra site-packages (e.g. a host venv mounted read-only that holds onnxruntime). It is APPENDED, so the
# container's own numpy/torch keep priority; only modules missing from the container (onnxruntime) are taken from it.
for _p in filter(None, os.environ.get("ORT_SITE", "").split(os.pathsep)):
    if _p not in sys.path:
        sys.path.append(_p)

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_aux  # noqa: E402
SIZE = 640
FRAME_BYTES = SIZE * SIZE * 3
FEAT_SHAPES = [(1, 256, 80, 80), (1, 256, 40, 40), (1, 256, 20, 20)]       # RT-DETR encoder outputs (float32 for the CPU decoder)
FEAT_ELEMS = [int(np.prod(sh)) for sh in FEAT_SHAPES]
FEAT_BYTES = 4 * sum(FEAT_ELEMS)


def feat_views(buf, slots):
    """[slot][3] float32 views over a shared-memory buffer."""
    out, off = [], 0
    for _ in range(slots):
        row = []
        for sh, n in zip(FEAT_SHAPES, FEAT_ELEMS):
            row.append(np.ndarray(sh, dtype=np.float32, buffer=buf, offset=off)); off += 4 * n
        out.append(row)
    return out
CARDS = ["0484:80:00.0", "0483:70:00.0", "0482:60:00.0", "0481:50:00.0",
         "0485:90:00.0", "0486:a0:00.0", "0182:60:00.0", "0181:50:00.0"]
TICKS = os.sysconf("SC_CLK_TCK")


# ----------------------------------------------------------------------------------------------- environment helpers
def card_env(bdf: str) -> dict:
    out = subprocess.run(["bash", "-c", f"cd {HERE} && source spyre_env.sh {bdf} >/dev/null && env -0"],
                         capture_output=True, check=True).stdout.decode()
    return dict(kv.split("=", 1) for kv in out.split("\0") if "=" in kv)


def ffmpeg_env(a) -> dict:
    """Environment for ffmpeg only (LD_LIBRARY_PATH for an ffmpeg that lives outside the system, e.g. a conda one)."""
    env = dict(os.environ)
    if a.ffmpeg_libs:
        env["LD_LIBRARY_PATH"] = a.ffmpeg_libs + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env


def pct(v, q: float) -> float:
    s = sorted(v)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))] if s else float("nan")


def normalise_rtsp(url: str) -> str:
    """Percent-encode the password so '@', '$', '#' inside it cannot break the URL (the last '@' before the host separates credentials)."""
    from urllib.parse import quote
    if not url.lower().startswith("rtsp://"):
        raise SystemExit("not an rtsp:// URL (line hidden: it may contain a password)")
    rest = url[7:]
    at = rest.rfind("@", 0, rest.find("/", rest.rfind("@") + 1) if rest.find("/", rest.rfind("@") + 1) >= 0 else len(rest))
    if at < 0:
        return url
    user, _, pw = rest[:at].partition(":")
    return f"rtsp://{quote(user, safe='')}:{quote(pw, safe='')}@{rest[at + 1:]}"


def load_rtsp_file(path: str) -> list[str]:
    urls = [normalise_rtsp(l.strip()) for l in Path(path).read_text().splitlines() if l.strip() and not l.strip().startswith("#")]
    if not urls:
        raise SystemExit(f"{path}: no RTSP URL")
    return urls


# ----------------------------------------------------------------------------------------------- camera feeder process
def camera_proc(cam: int, card: int, a, video: str | None, frames_dir: str | None, shm_name: str, free_q, job_q,
                stop, started, ffpids, captured, dropped, offset_s: float):
    shm = shared_memory.SharedMemory(name=shm_name)
    ring = np.ndarray((a.slots, SIZE, SIZE, 3), dtype=np.uint8, buffer=shm.buf)
    proc = None
    try:
        if video:
            vf = (f"fps={a.fps},scale={SIZE}:-2:flags=bilinear,pad={SIZE}:{SIZE}:(ow-iw)/2:(oh-ih)/2:color=0x727272")
            urls = getattr(a, "rtsp_urls", None)
            if urls:                                    # real cameras: no looping / pacing, the camera sets the rate
                video = urls[cam % len(urls)]
                cmd = [a.ffmpeg, "-v", "error", "-nostdin", "-rtsp_transport", "tcp", "-timeout", "15000000"]
            else:
                cmd = [a.ffmpeg, "-v", "error", "-nostdin", "-re", "-stream_loop", "-1"]
                if offset_s > 0:
                    cmd += ["-ss", f"{offset_s:.2f}"]
            if a.ff_filter_threads:
                cmd += ["-filter_threads", str(a.ff_filter_threads), "-filter_complex_threads", str(a.ff_filter_threads)]
            cmd += ["-threads", str(a.ff_threads), "-i", video, "-vf", vf, "-an", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0, env=ffmpeg_env(a))
            ffpids[cam] = proc.pid
            buf = bytearray(FRAME_BYTES)
            mv = memoryview(buf)
            def next_frame():
                got = 0
                while got < FRAME_BYTES:
                    n = proc.stdout.readinto(mv[got:])
                    if not n:
                        return None
                    got += n
                return np.frombuffer(buf, np.uint8).reshape(SIZE, SIZE, 3)
        else:
            from PIL import Image
            files = sorted(p for p in Path(frames_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            pre = []
            for f in files[: a.preload]:
                im = Image.open(f).convert("RGB")
                r = SIZE / max(im.width, im.height)
                im = im.resize((int(im.width * r), int(im.height * r)), Image.BILINEAR)
                c = Image.new("RGB", (SIZE, SIZE), (114, 114, 114)); c.paste(im, ((SIZE - im.width) // 2, (SIZE - im.height) // 2))
                pre.append(np.asarray(c))
            state = {"i": random.randrange(len(pre)), "next": time.time()}
            def next_frame():
                state["next"] += 1.0 / a.fps
                dt = state["next"] - time.time()
                if dt > 0:
                    time.sleep(dt)
                state["i"] = (state["i"] + 1) % len(pre)
                return pre[state["i"]]
        started[cam] = 1
        while not stop.is_set():
            fr = next_frame()
            if fr is None:
                break
            t_cap = time.time()
            captured[cam] += 1
            try:
                slot = free_q.get_nowait()
            except pyqueue.Empty:
                dropped[cam] += 1
                continue
            ring[slot][:] = fr
            job_q.put((slot, cam, t_cap))
    finally:
        if proc is not None:
            proc.kill()
            proc.wait()
        shm.close()


_LUT16 = (np.arange(256, dtype=np.float32) * np.float32(1.0 / 255.0)).astype(np.float16)   # same arithmetic as the numpy path below: bit-identical


def to_input(frame: np.ndarray, fast: bool) -> np.ndarray:
    """uint8 [H,W,3] -> contiguous FP16 [1,3,H,W] in 0..1. fast = one table lookup instead of three passes (same values)."""
    if fast:
        return np.ascontiguousarray(_LUT16[frame].transpose(2, 0, 1))[None]
    return np.ascontiguousarray((frame.transpose(2, 0, 1).astype(np.float32) * np.float32(1.0 / 255.0)).astype(np.float16)[None])


class _MockStages:
    """Stand-in for the three RT-DETR stages (Spyre A, CPU AIFI, Spyre C), split like the measured 5.45 / 9.75 / 12.54 ms."""
    def __init__(self, total_ms, feats):
        self.t, self.feats = total_ms / 1000.0, feats
    def run_a(self, x):
        time.sleep(0.196 * self.t); return {}
    def run_b(self, env):
        time.sleep(0.351 * self.t)
    def run_c(self, env):
        time.sleep(0.451 * self.t); return self.feats


class _PipeStages:
    def __init__(self, torch, pipe):
        self.torch, self.pipe = torch, pipe
    def run_a(self, x):
        return self.pipe.run_a(self.torch.from_numpy(x))
    def run_b(self, env):
        self.pipe.run_b(env)
    def run_c(self, env):
        return self.pipe.run_c(env)


def device_pipelined(idx, a, stages, prep_q, out_q, stop, busy, put_until):
    """Single device thread, software-pipelined across frames: A(N+1) is issued before C(N) so the card works while the CPU runs AIFI(N).
    Only this thread calls Spyre (one call at a time, never concurrently). busy = card time only (A + C), not waiting for the CPU AIFI."""
    import threading
    from collections import deque
    aifi_q = pyqueue.Queue()
    def aifi():
        while not stop.is_set():
            try:
                item = aifi_q.get(timeout=0.2)
            except pyqueue.Empty:
                continue
            stages.run_b(item["env"]); item["done"].set()
    threading.Thread(target=aifi, daemon=True).start()
    pending = deque()
    while not stop.is_set():
        if len(pending) < a.overlap_depth:
            try:
                x, cam, t_cap, t0 = prep_q.get(timeout=0.0 if pending else 0.2)
            except pyqueue.Empty:
                x = None
            if x is not None:
                t1 = time.time(); env = stages.run_a(x); ta = time.time() - t1
                item = {"env": env, "cam": cam, "t_cap": t_cap, "t0": t0, "t1": t1, "dev": ta, "done": threading.Event()}
                pending.append(item); aifi_q.put(item)
                continue
        if not pending:
            continue
        item = pending[0]
        while not item["done"].wait(0.2):
            if stop.is_set():
                return
        tc = time.time(); heads = stages.run_c(item["env"]); t2 = time.time()
        pending.popleft()
        busy[idx] += item["dev"] + (t2 - tc)
        put_until(out_q, (heads, item["cam"], item["t_cap"], item["t0"], item["t1"], t2))


def overlap_loop(idx, a, ring, free_q, job_q, stop, busy, dev_fn, mock_feats, feat_free_q, fviews, dec_q, dec_drops, stages=None):
    """Software pipeline inside one card worker (decoder-pool mode): while the card runs frame N, a thread converts frame N+1 and another
    copies the result of frame N-1 to shared memory and hands it to the CPU decoder pool. Device calls stay on this thread only."""
    import threading
    prep_q, out_q = pyqueue.Queue(maxsize=2), pyqueue.Queue(maxsize=2)

    def put_until(q, item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.2); return True
            except pyqueue.Full:
                continue
        return False

    def prep():                                           # frame N+1: ring slot -> FP16 tensor
        while not stop.is_set():
            try:
                slot, cam, t_cap = job_q.get(timeout=0.2)
            except pyqueue.Empty:
                continue
            t0 = time.time()
            x = to_input(ring[slot], a.fast_convert)
            free_q.put(slot)
            put_until(prep_q, (x, cam, t_cap, t0))

    def out():                                            # frame N-1: result -> shared memory -> decoder pool
        while not stop.is_set():
            try:
                heads, cam, t_cap, t0, t1, t2 = out_q.get(timeout=0.2)
            except pyqueue.Empty:
                continue
            try:
                slot2 = feat_free_q.get(timeout=0.5)
            except pyqueue.Empty:
                dec_drops[idx] += 1
                continue
            for arr, view in zip(heads, fviews[slot2]):
                view[...] = arr
            dec_q.put((idx, slot2, cam, t_cap, t0, t1, t2))

    for fn in (prep, out):
        threading.Thread(target=fn, daemon=True).start()
    if a.overlap == 2:
        device_pipelined(idx, a, stages, prep_q, out_q, stop, busy, put_until)
        return
    while not stop.is_set():
        try:
            x, cam, t_cap, t0 = prep_q.get(timeout=0.2)
        except pyqueue.Empty:
            continue
        t1 = time.time()                                  # device start: convert_ms below = convert + wait for the device, device_ms = card only
        if dev_fn is None:
            time.sleep(a.mock_device_ms / 1000.0); heads = mock_feats
        else:
            heads = dev_fn(x)
        t2 = time.time()
        busy[idx] += (t2 - t1)
        put_until(out_q, (heads, cam, t_cap, t0, t1, t2))


# ----------------------------------------------------------------------------------------------- card worker process
def worker_proc(idx: int, env: dict, a, shm_name: str, free_q, job_q, res_q, ready, stop, busy,
                feat_shm_name=None, feat_free_q=None, dec_q=None, dec_drops=None):
    os.environ.update(env)
    wd = Path(f"/tmp/bench_server_cwd_{os.getpid()}_{idx}"); wd.mkdir(parents=True, exist_ok=True); os.chdir(wd)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(a.threads)
    shm = shared_memory.SharedMemory(name=shm_name)
    ring = np.ndarray((a.slots, SIZE, SIZE, 3), dtype=np.uint8, buffer=shm.buf)
    sys.path.insert(0, str(HERE))
    dev_fn = post = None
    mock_feats = None
    dec_sess = None
    pool = feat_free_q is not None
    fshm = fviews = None
    if pool:
        fshm = shared_memory.SharedMemory(name=feat_shm_name)
        fviews = feat_views(fshm.buf, a.feat_slots)
    if a.detector == "rtdetr" and a.mock_device_ms is not None:
        rng = np.random.default_rng(idx)
        mock_feats = [(rng.standard_normal(sh) * 0.5).astype(np.float32) for sh in FEAT_SHAPES]
    if a.detector == "rtdetr" and not pool:
        # decoder (enc heads, TopK, 3 deformable-attention layers) on CPU via onnxruntime; real or mock encoder
        try:
            import onnxruntime as ort
        except ImportError:
            raise SystemExit("--detector rtdetr needs onnxruntime in this Python (decoder runs on the CPU)")
        from spyre_run_rtdetr import FEATS, SLUG, dets as rt_dets
        so = ort.SessionOptions(); so.intra_op_num_threads = a.dec_threads; so.inter_op_num_threads = 1
        dec_sess = ort.InferenceSession(str(HERE / "models" / SLUG / a.decoder_onnx), so, providers=["CPUExecutionProvider"])
        def post(feats):
            logits, boxes = dec_sess.run(None, dict(zip(FEATS, feats)))
            return rt_dets(logits, boxes, a.conf)
        if mock_feats is not None:
            for _ in range(3):
                post(mock_feats)
    if a.mock_device_ms is None:
        import importlib.util
        import torch
        torch.set_num_threads(a.threads)
        if a.backend == "sendnn":
            import torch_sendnn  # noqa: F401
        x0 = torch.from_numpy(np.random.default_rng(idx).random((1, 3, SIZE, SIZE), dtype=np.float32)).half().contiguous()
        if a.detector == "rtdetr":
            import argparse as _ap
            import onnx_torch
            from spyre_run_rtdetr import Pipe, SLUG
            mdir = HERE / "models" / SLUG
            pipe = Pipe(torch, onnx_torch, mdir, _ap.Namespace(backend=a.backend))
            def dev_fn(x):
                with torch.no_grad():
                    return pipe(torch.from_numpy(x))
            run0 = lambda: dev_fn(x0.numpy())  # noqa: E731
        else:
            from spyre_run_yolo11m_cut import postprocess
            from yolo11m_head_decode import decode_heads
            post = lambda heads: postprocess(decode_heads(heads), a.conf, a.iou)  # noqa: E731
            mdir = HERE / "models" / "yolo11m_traffic_spyre_cut"
            spec = importlib.util.spec_from_file_location("spyre_gen_yolo11m", str(mdir / "model.py"))
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            model = mod.load_model(weights_path=mdir / "weights_fp16.pt", device="cpu").eval()
            holder = {}
            def dev_fn(x):
                with torch.no_grad():
                    o = holder["comp"](torch.from_numpy(x))
                return [t.detach().cpu().float().numpy() for t in o]
            run0 = lambda: dev_fn(x0.numpy())  # noqa: E731
        for attempt in range(1, 4):
            try:
                torch._dynamo.reset()
                if a.detector != "rtdetr":
                    holder["comp"] = torch.compile(model, backend=a.backend, dynamic=False)
                for _ in range(a.warmup_frames):
                    run0()
                break
            except Exception as e:  # noqa: BLE001
                print(f"worker {idx}: compile attempt {attempt}: {str(e).splitlines()[-1][:140]}", file=sys.stderr, flush=True)
                if attempt == 3:
                    raise
                time.sleep(3)
    ready.put(("card", idx))
    out, t_flush = [], time.time()
    if a.overlap and pool:
        stages = None
        if a.overlap == 2:
            if a.detector != "rtdetr":
                raise SystemExit("--overlap 2 is for --detector rtdetr (three-stage encoder)")
            stages = _MockStages(a.mock_device_ms, mock_feats) if a.mock_device_ms is not None else _PipeStages(torch, pipe)
        overlap_loop(idx, a, ring, free_q, job_q, stop, busy, dev_fn, mock_feats, feat_free_q, fviews, dec_q, dec_drops, stages)
        shm.close()
        return
    while not stop.is_set():
        try:
            slot, cam, t_cap = job_q.get(timeout=0.2)
        except pyqueue.Empty:
            continue
        t0 = time.time()
        x = to_input(ring[slot], a.fast_convert)
        free_q.put(slot)                                   # frame copied out: ring slot can be reused
        t1 = time.time()
        if dev_fn is None:
            time.sleep(a.mock_device_ms / 1000.0)
            heads = mock_feats
            t2 = time.time()
        else:
            heads = dev_fn(x)
            t2 = time.time()
        if pool:
            try:
                slot2 = feat_free_q.get(timeout=0.5)
            except pyqueue.Empty:
                dec_drops[idx] += 1                       # decoder pool saturated: drop this frame
                busy[idx] += (t2 - t1)
                continue
            for arr, view in zip(heads, fviews[slot2]):
                view[...] = arr
            busy[idx] += (t2 - t1)
            dec_q.put((idx, slot2, cam, t_cap, t0, t1, t2))
            continue
        bx = None
        if post is not None and heads is not None:
            d_ = post(heads)
            if a.aux:
                bx = bench_aux.dets_to_boxes(d_, a.detector)
        if a.extra_cpu_ms:
            end = time.perf_counter() + a.extra_cpu_ms / 1000.0
            while time.perf_counter() < end:
                pass
        t3 = time.time()
        busy[idx] += (t2 - t1)
        out.append((cam, idx, t_cap, t0, t1, t2, t3, bx))
        if t3 - t_flush > 0.5:
            res_q.put(out); out, t_flush = [], t3
    if out:
        res_q.put(out)
    shm.close()


def decoder_proc(didx: int, a, feat_shm_names, feat_free_qs, dec_q, res_q, ready, stop):
    """CPU pool for the RT-DETR decoder (onnxruntime). One thread per process by default; many processes."""
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(a.dec_threads)
    sys.path.insert(0, str(HERE))
    import onnxruntime as ort
    from spyre_run_rtdetr import FEATS, SLUG, dets as rt_dets
    so = ort.SessionOptions(); so.intra_op_num_threads = a.dec_threads; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(HERE / "models" / SLUG / a.decoder_onnx), so, providers=["CPUExecutionProvider"])
    shms = [shared_memory.SharedMemory(name=n) for n in feat_shm_names]
    views = [feat_views(sh.buf, a.feat_slots) for sh in shms]
    rng = np.random.default_rng(100 + didx)
    warm = [(rng.standard_normal(sh) * 0.5).astype(np.float32) for sh in FEAT_SHAPES]
    for _ in range(3):
        sess.run(None, dict(zip(FEATS, warm)))
    ready.put(("dec", didx))
    out, t_flush = [], time.time()
    while not stop.is_set():
        try:
            card, slot, cam, t_cap, t0, t1, t2 = dec_q.get(timeout=0.2)
        except pyqueue.Empty:
            continue
        logits, boxes = sess.run(None, dict(zip(FEATS, views[card][slot])))
        d_ = rt_dets(logits, boxes, a.conf)
        feat_free_qs[card].put(slot)
        t3 = time.time()
        out.append((cam, card, t_cap, t0, t1, t2, t3, bench_aux.dets_to_boxes(d_, "rtdetr") if a.aux else None))
        if t3 - t_flush > 0.5:
            res_q.put(out); out, t_flush = [], t3
    if out:
        res_q.put(out)


# ----------------------------------------------------------------------------------------------- /proc sampling
def read_cpu() -> dict[int, tuple[int, int]]:
    cpus = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu") and line[3].isdigit():
            f = line.split()
            v = list(map(int, f[1:9]))
            idle = v[3] + v[4]
            cpus[int(f[0][3:])] = (sum(v), idle)
    return cpus


def numa_map() -> dict[int, list[int]]:
    out = {}
    for d in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
        cpus = []
        for part in (d / "cpulist").read_text().strip().split(","):
            if part:
                lo, _, hi = part.partition("-")
                cpus += list(range(int(lo), int(hi or lo) + 1))
        out[int(d.name[4:])] = cpus
    return out


def proc_ticks(pids) -> int:
    t = 0
    for p in pids:
        try:
            f = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()
            t += int(f[11]) + int(f[12])
        except (OSError, IndexError, ValueError):
            pass
    return t


def read_purr() -> int | None:
    """Sum of PURR over all CPUs from /proc/ppc64/lparcfg (PowerVM): delta / timebase = physical cores consumed."""
    try:
        for line in Path("/proc/ppc64/lparcfg").read_text().splitlines():
            if line.startswith("purr="):
                return int(line.split("=")[1])
    except (OSError, ValueError):
        pass
    return None


def lpar_info() -> dict:
    out = {}
    try:
        for line in Path("/proc/ppc64/lparcfg").read_text().splitlines():
            k, _, v = line.partition("=")
            if k in ("partition_entitled_capacity", "partition_max_entitled_capacity", "capacity_weight", "shared_processor_mode",
                     "capped", "pool_capacity", "system_active_processors", "partition_active_processors", "DesEntCap"):
                out[k] = v
    except OSError:
        pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("timebase"):
                out["timebase"] = int(line.split(":")[1])
                break
    except OSError:
        pass
    return out


def meminfo() -> dict:
    m = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        m[k] = int(v.split()[0])
    return m


class Sampler(threading.Thread):
    def __init__(self, groups: dict):
        super().__init__(daemon=True)
        self.groups, self.stop_ev, self.samples = groups, threading.Event(), []

    def run(self):
        prev, pt = read_cpu(), {g: proc_ticks(p()) for g, p in self.groups.items()}
        t_prev = time.time()
        while not self.stop_ev.wait(1.0):
            cur, now = read_cpu(), time.time()
            ct = {g: proc_ticks(p()) for g, p in self.groups.items()}
            dt = max(now - t_prev, 1e-6)
            busy = {c: 1 - (cur[c][1] - prev[c][1]) / max(cur[c][0] - prev[c][0], 1) for c in cur if c in prev}
            purr = read_purr()
            self.samples.append({"t": now, "purr": purr, "cpu_busy": busy,
                                 "group_cores": {g: (ct[g] - pt[g]) / TICKS / dt for g in ct},
                                 "mem_avail_kb": meminfo()["MemAvailable"]})
            prev, pt, t_prev = cur, ct, now


# ----------------------------------------------------------------------------------------------- benchmark driver
def run_step(ctx, a, N: int, cards: int, shms, free_qs, job_qs, workers, results, res_lock, busy, video, video_dur,
             decs=(), dec_drops=None, aux=None) -> dict:
    stop = ctx.Event()
    if aux:
        aux["cascade"].reset(); aux["ncams"] = N; aux["frame_idx"] = {}
        with aux["lock"]:
            aux["res"].clear()
        drops0, busyx0 = list(aux["drops"]), list(aux["busy"])
    started = ctx.Array("i", N, lock=False)
    ffpids = ctx.Array("i", N, lock=False)
    captured = ctx.Array("q", N, lock=False)
    dropped = ctx.Array("q", N, lock=False)
    procs = []
    for cam in range(N):
        off = (cam * a.stagger) % max(video_dur - 1.0, 1.0) if video and video_dur else 0.0
        p = ctx.Process(target=camera_proc, args=(cam, cam % cards, a, video, a.frames, shms[cam % cards].name, free_qs[cam % cards],
                                                   job_qs[cam % cards], stop, started, ffpids, captured, dropped, off))
        p.start(); procs.append(p); time.sleep(a.spawn_gap)
    t_wait = time.time()
    while sum(started) < N and time.time() - t_wait < 90:
        time.sleep(0.2)
    n_started = sum(started)
    groups = {"ffmpeg_decode": lambda: [ffpids[i] for i in range(N) if ffpids[i]],
              "camera_feeders": lambda: [p.pid for p in procs], "card_workers": lambda: [w.pid for w in workers],
              "bench_main": lambda: [os.getpid()]}
    if decs:
        groups["decoder_pool"] = lambda: [d.pid for d in decs]
    if aux:
        groups["aux_workers"] = lambda: [p.pid for p in aux["procs"]]
    dd0 = list(dec_drops) if dec_drops is not None else None
    if aux:
        aux["active"].set()
    time.sleep(a.warmup)
    sam = Sampler(groups); sam.start()
    busy0, cap0, drp0 = list(busy), list(captured), list(dropped)
    if aux:
        drops0, busyx0 = list(aux["drops"]), list(aux["busy"])
        with aux["lock"]:
            aux["res"].clear()
        aux["cascade"].reset()
    t0 = time.time()
    time.sleep(a.seconds)
    t1 = time.time()
    sam.stop_ev.set(); sam.join()
    if aux:
        drops1, busyx1 = list(aux["drops"]), list(aux["busy"])
        casc_stats = dict(aux["cascade"].stats)
    cap1, drp1, busy1 = list(captured), list(dropped), list(busy)
    dd1 = list(dec_drops) if dec_drops is not None else None
    if aux:
        aux["active"].clear()
    stop.set()
    for p in procs:
        p.join(timeout=15)
        if p.is_alive():
            p.kill()
    time.sleep(2.0)                                         # let in-flight frames finish
    # drain stale ring slots of frames that were queued when the step ended
    for c in range(cards):
        while True:
            try:
                job_qs[c].get_nowait()
            except pyqueue.Empty:
                break
    with res_lock:
        rs = [r for r in results if t0 <= r[2] < t1]
    dur = t1 - t0
    per_cam = []
    lat_all = []
    for cam in range(N):
        mine = [r for r in rs if r[0] == cam]
        lat = [(r[6] - r[2]) * 1000 for r in mine]
        lat_all += lat
        fps_proc = len(mine) / dur
        fps_cap = (cap1[cam] - cap0[cam]) / dur
        drop = (drp1[cam] - drp0[cam])
        ok = fps_proc >= (1 - a.max_drop) * a.fps and bool(lat) and pct(lat, 95) <= a.slo_ms
        per_cam.append({"cam": cam, "card": cam % cards, "capture_fps": round(fps_cap, 2), "processed_fps": round(fps_proc, 2),
                        "queue_drops": drop, "p95_ms": round(pct(lat, 95), 1) if lat else None, "ok": ok})
    stage = {}
    if rs:
        stage = {"queue_wait_ms_p50": round(statistics.median((r[3] - r[2]) * 1000 for r in rs), 2),
                 "convert_ms_p50": round(statistics.median((r[4] - r[3]) * 1000 for r in rs), 2),
                 "device_ms_p50": round(statistics.median((r[5] - r[4]) * 1000 for r in rs), 2),
                 "cpu_post_ms_p50": round(statistics.median((r[6] - r[5]) * 1000 for r in rs), 2)}
    per_card = []
    for c in range(cards):
        n = sum(1 for r in rs if r[1] == c)
        per_card.append({"card": c, "fps": round(n / dur, 1), "device_busy_pct": round(100 * (busy1[c] - busy0[c]) / dur, 1)})
    s = sam.samples
    ncpu = len(s[0]["cpu_busy"]) if s else 0
    tot_busy = [sum(x["cpu_busy"].values()) for x in s]                  # in logical CPUs
    numa = {}
    for node, cpus in numa_map().items():
        numa[f"node{node}"] = round(100 * statistics.fmean(sum(x["cpu_busy"].get(c, 0) for c in cpus) / max(len(cpus), 1) for x in s), 1) if s else None
    groups_cores = {g: round(statistics.fmean(x["group_cores"][g] for x in s), 2) for g in groups} if s else {}
    mem0, mem1 = (s[0]["mem_avail_kb"], s[-1]["mem_avail_kb"]) if s else (0, 0)
    lp = lpar_info()
    physc = None
    if s and lp.get("timebase") and all(x["purr"] is not None for x in s) and len(s) > 1:
        physc = round((s[-1]["purr"] - s[0]["purr"]) / (s[-1]["t"] - s[0]["t"]) / lp["timebase"], 2)
    aux_rep, aux_ok = {}, True
    if aux:
        with aux["lock"]:
            ar = [r for r in aux["res"] if t0 <= r[1] < t1]
        for j, kd in enumerate(aux["kinds"]):
            mine = [(r[2] - r[1]) * 1000 for r in ar if r[0] == kd]
            dr = drops1[j] - drops0[j]
            done = len(mine)
            ok_k = (not mine or pct(mine, 95) <= a.slo_ms) and (dr <= a.max_drop * max(done + dr, 1))
            aux_ok = aux_ok and ok_k
            aux_rep[kd] = {"jobs_per_s": round(done / dur, 2), "p50_ms": round(pct(mine, 50), 1) if mine else None,
                           "p95_ms": round(pct(mine, 95), 1) if mine else None, "queue_drops": dr,
                           "card_busy_pct": round(100 * (busyx1[j] - busyx0[j]) / dur, 1), "ok": ok_k}
            if kd == "crop":                                   # busy[] holds ffmpeg CPU seconds (rusage), not card time
                cpu_s = busyx1[j] - busyx0[j]
                aux_rep[kd]["decode_cpu_cores"] = round(cpu_s / dur, 2)
                aux_rep[kd]["decode_cpu_ms_per_crop"] = round(1000 * cpu_s / max(done, 1), 1)
                aux_rep[kd]["frames_decoded_per_crop"] = round(cpu_s * 1000 / max(aux["main_info"]["f_ms"], 1e-9) / max(done, 1), 1)
        cs = dict(casc_stats)
        if cs.get("tracks_closed"):
            cs["mean_closed_track_life_frames"] = round(cs["closed_age_frames"] / cs["tracks_closed"], 1)
        if cs.get("frames"):
            cs["vehicles_per_frame"] = round(cs["vehicle_dets"] / cs["frames"], 2)
        aux_rep["cascade"] = cs
    cams_ok = sum(1 for c in per_cam if c["ok"])
    capture_short = [c["cam"] for c in per_cam if c["capture_fps"] < 0.97 * a.fps]
    tot_fps = len(rs) / dur
    res = {
        "cameras": N, "cameras_started": n_started, "target_fps_per_camera": a.fps, "seconds": round(dur, 1),
        "target_total_fps": round(N * a.fps, 1), "processed_total_fps": round(tot_fps, 1),
        "processed_vs_target_pct": round(100 * tot_fps / (N * a.fps), 1),
        "capture_total_fps": round(sum(c["capture_fps"] for c in per_cam), 1),
        "decoder_not_realtime_cameras": capture_short,
        "queue_drops_total": sum(c["queue_drops"] for c in per_cam),
        "decoder_pool_drops_total": (sum(dd1) - sum(dd0)) if dd1 is not None else None,
        "latency_ms": {"p50": round(pct(lat_all, 50), 1), "p95": round(pct(lat_all, 95), 1), "p99": round(pct(lat_all, 99), 1)} if lat_all else None,
        "stage_ms": stage, "per_card": per_card,
        "cpu": {"logical_cpus": ncpu,
                "busy_logical_cpus_mean": round(statistics.fmean(tot_busy), 2) if s else None,
                "busy_logical_cpus_max": round(max(tot_busy), 2) if s else None,
                "busy_pct_of_all": round(100 * statistics.fmean(tot_busy) / max(ncpu, 1), 1) if s else None,
                "physical_cores_consumed_from_purr": physc, "lpar": lp,
                "per_numa_busy_pct": numa, "cores_by_group": groups_cores,
                "note": "cores = CPU-seconds per second (logical CPUs; with SMT8, physical cores needed are lower)"},
        "ram_available_change_mb": round((mem1 - mem0) / 1024, 1),
        "sla": {"fps_min_pct_of_target": round(100 * (1 - a.max_drop)), "p95_max_ms": a.slo_ms,
                "cameras_ok": cams_ok, "all_cameras_ok": cams_ok == N and not capture_short},
        "per_camera": per_cam if N <= 64 else per_cam[:64],
    }
    if aux:
        res["aux"] = aux_rep
        res["sla"]["aux_ok"] = aux_ok
        res["sla"]["pipeline_ok"] = res["sla"]["all_cameras_ok"] and aux_ok
    print(f"\n== {N} cameras @ {a.fps} fps ==", flush=True)
    print(f"  processed {res['processed_total_fps']} / target {res['target_total_fps']} fps ({res['processed_vs_target_pct']}%), "
          f"drops {res['queue_drops_total']}" + (f", decoder-pool drops {res['decoder_pool_drops_total']}" if res['decoder_pool_drops_total'] is not None else "") +
          f", decoder-short cams {len(capture_short)}", flush=True)
    if res["latency_ms"]:
        print(f"  e2e latency ms p50/p95/p99 = {res['latency_ms']['p50']}/{res['latency_ms']['p95']}/{res['latency_ms']['p99']}  stages {stage}", flush=True)
    print(f"  physical cores consumed (PURR): {physc}  (lpar: entitled={lp.get('partition_entitled_capacity')} active_cpus={lp.get('partition_active_processors')})", flush=True)
    print(f"  cpu busy {res['cpu']['busy_logical_cpus_mean']} of {ncpu} logical CPUs ({res['cpu']['busy_pct_of_all']}%), "
          f"groups {groups_cores}, numa {numa}", flush=True)
    print("  cards fps/busy%: " + "  ".join(f"{c['fps']}/{c['device_busy_pct']}" for c in per_card), flush=True)
    if aux:
        for kd in aux["kinds"]:
            r_ = aux_rep[kd]
            busy_txt = (f"main-stream decode CPU {r_['decode_cpu_cores']} cores ({r_['decode_cpu_ms_per_crop']} ms, ~{r_['frames_decoded_per_crop']} frames per crop)" if kd == "crop"
                        else f"card busy {r_['card_busy_pct']}%")
            print(f"  aux {kd}: {r_['jobs_per_s']} jobs/s, p50/p95 {r_['p50_ms']}/{r_['p95_ms']} ms, drops {r_['queue_drops']}, "
                  f"{busy_txt} -> {'ok' if r_['ok'] else 'FAIL'}", flush=True)
        print(f"  cascade (this window): {aux_rep['cascade']}", flush=True)
    print(f"  SLA: {cams_ok}/{N} cameras ok -> {'PASS' if res['sla']['all_cameras_ok'] else 'FAIL'}"
          + (f"; aux stages {'ok' if aux_ok else 'FAIL'} -> PIPELINE {'PASS' if res['sla']['pipeline_ok'] else 'FAIL'}" if aux else ""), flush=True)
    (Path(a.out_dir) / f"timeseries_{N}cams.json").write_text(json.dumps(
        [{"t": round(x["t"] - t0, 1), "busy_logical_cpus": round(sum(x["cpu_busy"].values()), 2),
          "groups": {k: round(v, 2) for k, v in x["group_cores"].items()}} for x in s]))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", help="looping video file used by every simulated camera (use real 4MP H.265 footage)")
    ap.add_argument("--rtsp-file", help="text file, one RTSP URL per line (# = comment); camera i uses line i mod n. Real cameras instead of a looping file. "
                                        "Keep this file out of git (it holds passwords). Works with --aux (cascade jobs from real detections, fixed sample pixels); not with --crop-main")
    ap.add_argument("--detector", choices=["yolo11m", "rtdetr"], default="yolo11m",
                    help="rtdetr: encoder on Spyre (A, CPU AIFI, C) + decoder on CPU (onnxruntime needed in this Python)")
    ap.add_argument("--decoder-onnx", default="decoder_cut.onnx", help="decoder file under models/rtdetrv2_r18_enc3 (e.g. decoder_cut_q300_r.onnx = enc_bbox_head after TopK, exact)")
    ap.add_argument("--dec-procs", type=int, default=0,
                    help="rtdetr: CPU decoder pool size (0 = decode inline in each card worker, serialises card and decoder)")
    ap.add_argument("--feat-slots", type=int, default=4, help="rtdetr pool: feature-map slots per card (8.6 MB each, shared memory)")
    ap.add_argument("--dec-threads", type=int, default=1, help="onnxruntime threads per card worker (rtdetr decoder)")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg binary (must be able to decode the video's codec)")
    ap.add_argument("--ffmpeg-libs", default=None, help="LD_LIBRARY_PATH for that ffmpeg (set only for ffmpeg processes)")
    ap.add_argument("--source", choices=["ffmpeg", "frames"], default=None)
    ap.add_argument("--frames", default=None, help="dir of images for --source frames (decode cost is then NOT measured)")
    ap.add_argument("--preload", type=int, default=30)
    ap.add_argument("--sweep", type=int, nargs="+", default=[8], help="camera counts to test one after another")
    ap.add_argument("--cards", type=int, default=8)
    ap.add_argument("--fps", type=float, default=5.0, help="AI frames per second per camera")
    ap.add_argument("--seconds", type=float, default=40.0, help="measurement window per step")
    ap.add_argument("--warmup", type=float, default=8.0, help="seconds after cameras start, before measuring")
    ap.add_argument("--slo-ms", type=float, default=1000.0, help="end-to-end p95 limit")
    ap.add_argument("--max-drop", type=float, default=0.05, help="allowed fraction of frames not processed")
    ap.add_argument("--overlap", type=int, choices=[0, 1, 2], default=0, help="1 = convert N+1 and hand over N-1 while the card runs N; 2 = also run Spyre A(N+1) while the CPU does AIFI(N) (single device thread). Needs the decoder pool (--detector rtdetr)")
    ap.add_argument("--overlap-depth", type=int, default=2, help="--overlap 2: frames between Spyre A and Spyre C at once (2 = A(N+1) before C(N))")
    ap.add_argument("--fast-convert", action="store_true", help="EXPERIMENTAL, do not use with --overlap 1: uint8 -> FP16 by table lookup (same values). On the server (14 real cameras) it made the card workers much slower (77.6%% processed, 960 drops); suspected GIL contention, not verified")
    ap.add_argument("--slots", type=int, default=8, help="frames buffered per card (shared memory; podman needs --shm-size>=1g for 8 cards)")
    ap.add_argument("--ff-threads", type=int, default=1, help="ffmpeg decoder threads per camera")
    ap.add_argument("--ff-filter-threads", type=int, default=0, help="ffmpeg filter threads per camera (0 = ffmpeg default)")
    ap.add_argument("--threads", type=int, default=2, help="torch/BLAS threads per card worker")
    ap.add_argument("--extra-cpu-ms", type=float, default=0.0, help="busy CPU per frame emulating tracking/business logic")
    ap.add_argument("--stagger", type=float, default=1.7, help="seconds of start-offset between cameras (decorrelates bursts)")
    ap.add_argument("--spawn-gap", type=float, default=0.05)
    ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--backend", default="sendnn")
    ap.add_argument("--warmup-frames", type=int, default=5)
    ap.add_argument("--ready-timeout", type=float, default=900.0)
    ap.add_argument("--mock-device-ms", type=float, default=None, help="no Spyre/torch: sleep this long per frame instead of the card")
    ap.add_argument("--aux", nargs="*", default=[], choices=list(bench_aux.KINDS),
                    help="extra stages, ONE CARD EACH, taken from --cards (detection gets the rest): plate ocr face aroface")
    ap.add_argument("--plate-attempts", type=int, default=3, help="plate-detector jobs per vehicle (or person) track (cascade 1-3)")
    ap.add_argument("--plate-retry-frames", type=int, default=3, help="min frames between two attempts on the same track")
    ap.add_argument("--plate-min-px", type=float, default=40, help="vehicle box height (px of the 640 frame) needed to try a plate")
    ap.add_argument("--plate-hit", type=float, default=0.6, help="fraction of plate jobs that find a plate -> OCR job")
    ap.add_argument("--track-max-miss", type=int, default=5, help="frames a track survives without a match")
    ap.add_argument("--track-iou", type=float, default=0.15, help="tracker: min IoU to continue a track")
    ap.add_argument("--track-dist", type=float, default=0.8, help="tracker: or max centre distance in box diagonals (5 FPS: vehicles move a lot between frames)")
    ap.add_argument("--face-mode", choices=["frame", "person"], default="frame", help="frame: SCRFD every frame; person: per person track")
    ap.add_argument("--face-cams-frac", type=float, default=0.25, help="fraction of cameras with the face branch on")
    ap.add_argument("--face-min-px", type=float, default=60, help="person box height needed for a face attempt (--face-mode person)")
    ap.add_argument("--aro-per-face-frame", type=float, default=0.08, help="aroface jobs per detected face and frame (1-3 per face track)")
    ap.add_argument("--scrfd-size", type=int, default=512, choices=[320, 384, 480, 512])
    ap.add_argument("--ocr-batch", type=int, default=32); ap.add_argument("--face-batch", type=int, default=8)
    ap.add_argument("--batch-wait-ms", type=float, default=15.0, help="max wait to fill an OCR/aroface batch")
    ap.add_argument("--conf-plate", type=float, default=0.25); ap.add_argument("--conf-face", type=float, default=0.5)
    ap.add_argument("--aux-queue-max", type=int, default=64, help="aux queue length above which new jobs are dropped")
    ap.add_argument("--crop-main", default=None, help="MAIN-stream clip (e.g. 4MP, realistic GOP): plate / face-embedding jobs decode it "
                    "on demand with ffmpeg and crop the box (needs --aux plate and/or face)")
    ap.add_argument("--crop-mode", choices=["seek", "key"], default="seek",
                    help="seek: exact frame (decode from the previous keyframe); key: nearest preceding keyframe only")
    ap.add_argument("--crop-procs", type=int, default=4, help="CPU worker processes for the on-demand main-stream decode")
    ap.add_argument("--crop-gop-seconds", type=float, default=2.0, help="keyframe interval of the main stream (seek mode decodes ~half of it)")
    ap.add_argument("--crop-pool", type=int, default=6, help="real full-resolution frames of the main clip kept in /dev/shm for the crops")
    ap.add_argument("--mock-dets", action="store_true", help="dev only: synthesise detections when there is no real detector output")
    ap.add_argument("--out-dir", default="results_run/bench_server")
    a = ap.parse_args()

    if a.rtsp_file:
        if a.crop_main:
            raise SystemExit("--rtsp-file cannot be combined with --crop-main (crops are cut from a looping main-stream file); "
                             "--aux works: plate/OCR/face jobs follow the real detections, their pixels are the fixed samples")
        a.rtsp_urls = load_rtsp_file(a.rtsp_file)
        a.source = "ffmpeg"; a.video = "rtsp"          # sentinel: the real URL is chosen per camera in camera_proc
        print(f"[bench] {len(a.rtsp_urls)} real camera(s) from {a.rtsp_file}; camera i uses stream i mod {len(a.rtsp_urls)}", flush=True)
    video = a.video if a.source != "frames" else None
    if a.source is None:
        a.source = "ffmpeg" if a.video else "frames"
        video = a.video if a.source == "ffmpeg" else None
    if a.source == "ffmpeg":
        if not a.rtsp_file and (not a.video or not Path(a.video).is_file()):
            raise SystemExit("--video file required for --source ffmpeg")
        if not shutil.which(a.ffmpeg):
            raise SystemExit("ffmpeg not found here; use --source frames --frames DIR (decode cost then not measured) or --ffmpeg PATH")
        # pre-flight: this ffmpeg must really decode this file (Red Hat's ffmpeg-free has no H.264/H.265 decoder)
        pf = subprocess.run([a.ffmpeg, "-v", "error", "-nostdin", "-i", a.video, "-frames:v", "5", "-f", "null", "-"],
                            capture_output=True, text=True, env=ffmpeg_env(a)) if not a.rtsp_file else None
        if pf is not None and (pf.returncode != 0 or pf.stderr.strip()):
            raise SystemExit("ffmpeg cannot decode the video:\n" + (pf.stderr.strip() or f"exit code {pf.returncode}")[-800:] +
                             "\n-> use an ffmpeg with the codec: --ffmpeg PATH [--ffmpeg-libs DIR], or --source frames")
    elif not a.frames:
        raise SystemExit("--frames DIR required for --source frames")
    video_dur = 0.0
    if video and not a.rtsp_file and shutil.which(a.ffmpeg.replace("ffmpeg", "ffprobe")):
        r = subprocess.run([a.ffmpeg.replace("ffmpeg", "ffprobe"), "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video], capture_output=True, text=True)
        try:
            video_dur = float(r.stdout.strip())
        except ValueError:
            video_dur = 0.0
    main_info = None
    if a.crop_main:
        if not a.aux or not ({"plate", "face"} & set(a.aux)):
            raise SystemExit("--crop-main needs --aux plate and/or face")
        if not Path(a.crop_main).is_file():
            raise SystemExit(f"--crop-main file not found: {a.crop_main}")
        fp = a.ffmpeg.replace("ffmpeg", "ffprobe")
        r_ = subprocess.run([fp, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration",
                             "-of", "csv=p=0", a.crop_main], capture_output=True, text=True, env=ffmpeg_env(a))
        try:
            wh, du = r_.stdout.strip().splitlines()[:2]
            w_, h_ = (int(v) for v in wh.split(",")[:2]); main_info = {"w": w_, "h": h_, "dur": float(du.split(",")[-1])}
        except Exception:  # noqa: BLE001
            raise SystemExit(f"cannot probe {a.crop_main} with {fp}: {r_.stderr.strip()[-300:]}")
        pf = subprocess.run([a.ffmpeg, "-v", "error", "-nostdin", "-i", a.crop_main, "-frames:v", "3", "-f", "null", "-"], capture_output=True, text=True, env=ffmpeg_env(a))
        if pf.returncode != 0 or pf.stderr.strip():
            raise SystemExit("ffmpeg cannot decode --crop-main:\n" + pf.stderr.strip()[-500:])
        main_info = bench_aux.calibrate_main(a, ffmpeg_env(a), main_info)
        print(f"main stream for crops: {main_info['w']}x{main_info['h']}, {main_info['dur']:.1f} s, mode={a.crop_mode}, {a.crop_procs} crop procs; "
              f"MEASURED decode cost {main_info['f_ms']:.1f} ms CPU per full-res frame (process start {main_info['init_ms']:.0f} ms excluded), "
              f"GOP assumed {a.crop_gop_seconds} s", flush=True)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    total_cards = min(a.cards, len(CARDS))
    if "aroface" in a.aux and "face" not in a.aux:
        raise SystemExit("--aux aroface needs --aux face (its jobs come from the face detector)")
    cards = total_cards - len(a.aux)
    if cards < 1:
        raise SystemExit(f"--aux {a.aux} needs {len(a.aux)} card(s); only {total_cards} available")
    ctx = mp.get_context("spawn")

    shms = [shared_memory.SharedMemory(create=True, size=a.slots * FRAME_BYTES) for _ in range(cards)]
    free_qs = [ctx.Queue() for _ in range(cards)]
    job_qs = [ctx.Queue() for _ in range(cards)]
    for c in range(cards):
        for sl in range(a.slots):
            free_qs[c].put(sl)
    res_q, ready, stop = ctx.Queue(), ctx.Queue(), ctx.Event()
    busy = ctx.Array("d", cards, lock=False)
    workers, decs = [], []
    pool = a.detector == "rtdetr" and a.dec_procs > 0
    fshms = feat_free_qs = dec_q = dec_drops = None
    if pool:
        fshms = [shared_memory.SharedMemory(create=True, size=a.feat_slots * FEAT_BYTES) for _ in range(cards)]
        feat_free_qs = [ctx.Queue() for _ in range(cards)]
        for c in range(cards):
            for sl in range(a.feat_slots):
                feat_free_qs[c].put(sl)
        dec_q = ctx.Queue()
        dec_drops = ctx.Array("q", cards, lock=False)
    results, res_lock = [], threading.Lock()
    aux, aux_procs = None, []
    if a.aux:
        kinds = list(a.aux) + (["crop"] if a.crop_main else [])
        aq = {k: ctx.Queue() for k in kinds}
        aux = {"kinds": kinds, "queues": aq, "res": [], "lock": threading.Lock(), "procs": aux_procs, "res_q": ctx.Queue(),
               "busy": ctx.Array("d", len(kinds), lock=False), "drops": ctx.Array("q", len(kinds), lock=False),
               "cascade": bench_aux.Cascade(a, a.detector), "active": threading.Event(), "ncams": 0, "frame_idx": {},
               "frames_decoded": ctx.Array("q", 1, lock=False), "main_info": main_info}
    try:
        for c in range(cards):
            env = {} if a.mock_device_ms is not None else card_env(CARDS[c])
            w = ctx.Process(target=worker_proc, args=(c, env, a, shms[c].name, free_qs[c], job_qs[c], res_q, ready, stop, busy,
                                                       fshms[c].name if pool else None, feat_free_qs[c] if pool else None, dec_q, dec_drops))
            w.start(); workers.append(w); time.sleep(1.5)
        if aux:
            nxt = {"plate": aq.get("ocr"), "face": aq.get("aroface")}
            for j, k in enumerate(a.aux):
                env = {} if a.mock_device_ms is not None else card_env(CARDS[cards + j])
                pr = ctx.Process(target=bench_aux.aux_proc, args=(k, a, env, aq[k], nxt.get(k), aux["res_q"], ready, stop,
                                                                   aux["busy"], j, aq["crop"] if (a.crop_main and k == "face") else None))
                pr.start(); aux_procs.append(pr); time.sleep(1.5)
            if a.crop_main:
                bi_ = aux["kinds"].index("crop")
                dindex = {k: aux["kinds"].index(k) for k in a.aux}
                for ci in range(a.crop_procs):
                    cp = ctx.Process(target=bench_aux.crop_proc, args=(ci, a, aq["crop"], {"plate": aq.get("plate"), "aroface": aq.get("aroface")},
                                                                      aux["drops"], dindex, aux["res_q"], ready, stop, aux["busy"], bi_, main_info, aux["frames_decoded"]))
                    cp.start(); aux_procs.append(cp)
        if pool:
            for d in range(a.dec_procs):
                dp = ctx.Process(target=decoder_proc, args=(d, a, [f.name for f in fshms], feat_free_qs, dec_q, res_q, ready, stop))
                dp.start(); decs.append(dp)
        need = cards + len(decs) + len(aux_procs)          # aux_procs includes crop workers
        n_ready, t_w = 0, time.time()
        while n_ready < need:
            try:
                ready.get(timeout=1.0); n_ready += 1; continue
            except pyqueue.Empty:
                pass
            if any(not w.is_alive() for w in workers + decs + aux_procs) or time.time() - t_w > a.ready_timeout:
                raise SystemExit(f"worker died or timeout before ready ({n_ready}/{need} ready)")
        print(f"{cards} detection card worker(s)" + (f" + aux {a.aux} (one card each)" if aux else "") +
              f" ready ({'mock device' if a.mock_device_ms is not None else a.detector + ' on Spyre'}); "
              f"detector={a.detector}" + (f", CPU decoder pool={len(decs)} procs x {a.dec_threads} thread(s)" if pool else "") + f"; source={a.source}", flush=True)

        def offer(kind, item):
            j = aux["kinds"].index(kind)
            try:
                n_ = aux["queues"][kind].qsize()
            except NotImplementedError:
                n_ = 0
            if n_ > a.aux_queue_max:
                aux["drops"][j] += 1
            else:
                aux["queues"][kind].put(item)

        def feed(batch):
            now = time.time()
            for r in sorted(batch, key=lambda x: (x[0], x[2])):          # per camera in capture order (pool results arrive shuffled)
                cam, boxes = r[0], (r[7] if len(r) > 7 else None)
                if boxes is None and a.mock_dets:
                    fi = aux["frame_idx"][cam] = aux["frame_idx"].get(cam, 0) + 1
                    boxes = bench_aux.mock_boxes(cam, fi)
                if boxes is None:
                    continue
                jobs = aux["cascade"].update(cam, aux["ncams"], boxes)
                for b in jobs["plate"]:
                    if a.crop_main and "plate" in a.aux:
                        offer("crop", (now, cam, "plate", b))
                    elif "plate" in aux["kinds"]:
                        offer("plate", (now, cam, b))
                    elif "ocr" in aux["kinds"] and random.random() < a.plate_hit:
                        offer("ocr", (now, cam, None))
                for b in jobs["face"]:
                    offer("face", (now, cam, b))

        def collect():
            while not stop.is_set() or not res_q.empty():
                try:
                    batch = res_q.get(timeout=0.3)
                except pyqueue.Empty:
                    batch = None
                if batch:
                    with res_lock:
                        results.extend(batch)
                    if aux and aux["active"].is_set():
                        feed(batch)
                if aux:
                    while True:
                        try:
                            ab = aux["res_q"].get_nowait()
                        except pyqueue.Empty:
                            break
                        with aux["lock"]:
                            aux["res"].extend(ab)
        th = threading.Thread(target=collect, daemon=True); th.start()

        report = {"config": {k: v for k, v in vars(a).items()}, "host": {"logical_cpus": os.cpu_count()},
                  "decode": "real ffmpeg decode (real-time paced)" if a.source == "ffmpeg" else "NOT measured (preloaded frames)",
                  "steps": []}
        for N in a.sweep:
            report["steps"].append(run_step(ctx, a, N, cards, shms, free_qs, job_qs, workers, results, res_lock, busy, video, video_dur,
                                           decs, dec_drops, aux))
            if aux:
                for k in aux["kinds"]:                            # drop jobs still queued from this step
                    while True:
                        try:
                            aux["queues"][k].get_nowait()
                        except pyqueue.Empty:
                            break
            with res_lock:
                results.clear()
            # restore the free-slot ring (frames still in flight at step end are lost)
            for c in range(cards):
                while True:
                    try:
                        free_qs[c].get_nowait()
                    except pyqueue.Empty:
                        break
                for sl in range(a.slots):
                    free_qs[c].put(sl)
            if pool:                                       # decoder queue + feature slots back to the initial state
                while True:
                    try:
                        dec_q.get_nowait()
                    except pyqueue.Empty:
                        break
                time.sleep(1.0)
                for c in range(cards):
                    while True:
                        try:
                            feat_free_qs[c].get_nowait()
                        except pyqueue.Empty:
                            break
                    for sl in range(a.feat_slots):
                        feat_free_qs[c].put(sl)
        ok = [s["cameras"] for s in report["steps"] if s["sla"].get("pipeline_ok", s["sla"]["all_cameras_ok"])]
        report["max_cameras_passing_sla_in_sweep"] = max(ok) if ok else 0
        print(f"\nMax cameras passing the SLA in this sweep: {report['max_cameras_passing_sla_in_sweep']} "
              f"(SLA: processed >= {round(100*(1-a.max_drop))}% of {a.fps} fps and p95 <= {a.slo_ms} ms)", flush=True)
        (Path(a.out_dir) / "bench_server.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"saved {a.out_dir}/bench_server.json", flush=True)
    finally:
        stop.set()
        for w in workers + decs + aux_procs:
            w.join(timeout=10)
            if w.is_alive():
                w.kill()
        if main_info and main_info.get("tmpdir"):
            shutil.rmtree(main_info["tmpdir"], ignore_errors=True)
        for s in shms + (fshms or []):
            s.close()
            try:
                s.unlink()
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    main()
