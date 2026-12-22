#!/usr/bin/env python3
"""Auxiliary stages for bench_server.py: plate detector, plate OCR, face detector (SCRFD), face embedding (aroface).

What is real and what is synthetic (read this before quoting a number):
  * WORKLOAD RATE is driven by the real detections of the real video: a small IoU tracker per camera turns RT-DETR/yolo vehicle
    boxes into plate-detector jobs (1..--plate-attempts per vehicle track, only for boxes >= --plate-min-px tall). Face
    detection runs every frame on --face-cams-frac of the cameras (or per person track with --face-mode person).
  * Spyre + CPU COST is real: each aux model runs on its own Spyre card (one model per card: no multi-model-per-card), with the
    real compiled model, the real CPU pre/post-processing (crop+letterbox, YOLOv5/SCRFD decode+NMS, OCR attention decoder)
    and the real batch sizes (OCR 32, aroface 8, timeout 15 ms).
  * PIXELS: by default a fixed sample (a real frame). With --crop-main FILE every plate / face-embedding job goes through a
    main-stream crop service (crop_proc below) that models an ON-DEMAND decode of the full-resolution MAIN stream by a decoder that
    is already running (RTSP session open, no per-job process start): mode 'seek' = exact frame, decoded from the previous keyframe
    (frames = 1 + position inside the GOP, avg ~GOP/2), mode 'key' = nearest preceding keyframe only (1 frame; crop up to a GOP old).
    The per-frame decode CPU is MEASURED at start-up with real ffmpeg on this machine (marginal cost, process start excluded) and
    burnt as real CPU time per job; the crop itself is cut from real full-resolution frames of the clip (box position does not match
    the pixels in time: only the cost is meaningful).
  * Hit rates that depend on image content are parameters: --plate-hit (plate found in a vehicle crop -> OCR job),
    --aro-per-face-frame (embedding jobs per detected face and frame; 1-3 embeddings per face track).
Aux latency is asynchronous (not part of the 1 s camera SLA) but is checked: p95 <= --slo-ms and drops <= --max-drop."""
from __future__ import annotations

import importlib.util
import os
import queue as pyqueue
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KINDS = ("plate", "ocr", "face", "aroface")
# class ids per detector: RT-DETR is COCO (person 0; car 2, motorcycle 3, bus 5, truck 7); yolo11m_traffic: Car, Motorcycle, Primitive_Vehicle, person
VEHICLE = {"rtdetr": {2, 3, 5, 7}, "yolo11m": {0, 1, 2}}
PERSON = {"rtdetr": {0}, "yolo11m": {3}}
SIZE = 640


def dets_to_boxes(dets, detector: str) -> list:
    """detector output -> [(cls, x1, y1, x2, y2)] in pixels of the 640x640 frame."""
    out = []
    if dets is None:
        return out
    if detector == "rtdetr":                       # (cls, score, [cx, cy, w, h]) normalised to the 640 input
        for c, _s, b in dets:
            cx, cy, w, h = b
            out.append((int(c), (cx - w / 2) * SIZE, (cy - h / 2) * SIZE, (cx + w / 2) * SIZE, (cy + h / 2) * SIZE))
    else:                                          # rows x1,y1,x2,y2,score,cls
        for r in dets:
            out.append((int(r[5]), float(r[0]), float(r[1]), float(r[2]), float(r[3])))
    return out


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-9)


class Cascade:
    """Per-camera IoU tracker -> aux jobs. Lives in the bench main process (cheap: a few boxes per frame)."""

    def __init__(self, a, detector: str):
        self.a, self.detector = a, detector
        self.tracks: dict = {}
        self.stats = {"frames": 0, "vehicle_dets": 0, "vehicle_tracks": 0, "plate_jobs": 0, "person_tracks": 0, "face_jobs": 0,
                      "tracks_closed": 0, "closed_age_frames": 0}

    def reset(self):
        self.tracks = {}
        self.stats = {k: 0 for k in self.stats}

    def _match(self, key, boxes, min_h, max_att, retry):
        tr = self.tracks.setdefault(key, [])
        for t in tr:
            t["miss"] += 1
        jobs, used = [], set()
        for b in sorted(boxes, key=lambda x: -(x[3] - x[1]) * (x[4] - x[2])):
            box = b[1:]
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            diag = max(((box[2] - box[0]) ** 2 + (box[3] - box[1]) ** 2) ** 0.5, 1.0)
            best, bd = None, 1e18
            for t in tr:                                   # match: IoU above --track-iou OR centre distance below --track-dist box diagonals
                if id(t) in used:
                    continue
                tb = t["box"]
                d = ((((tb[0] + tb[2]) / 2 - cx) ** 2 + ((tb[1] + tb[3]) / 2 - cy) ** 2) ** 0.5) / diag
                if (_iou(tb, box) > self.a.track_iou or d < self.a.track_dist) and d < bd:
                    best, bd = t, d
            if best is None:
                best = {"box": box, "age": 0, "miss": 0, "att": 0, "last": -10 ** 9}
                tr.append(best)
                self.stats["vehicle_tracks" if key[0] == "v" else "person_tracks"] += 1
            used.add(id(best))
            best["box"], best["age"], best["miss"] = box, best["age"] + 1, 0
            if best["att"] < max_att and (box[3] - box[1]) >= min_h and best["age"] - best["last"] >= retry:
                best["att"] += 1; best["last"] = best["age"]
                jobs.append(box)
        for t in tr:
            if t["miss"] > self.a.track_max_miss:
                self.stats["tracks_closed"] += 1; self.stats["closed_age_frames"] += t["age"]
        tr[:] = [t for t in tr if t["miss"] <= self.a.track_max_miss]
        return jobs

    def update(self, cam: int, ncams: int, boxes: list) -> dict:
        """-> {'plate': [box,...], 'face': [box,...] or [None]} jobs triggered by this frame."""
        a, out = self.a, {"plate": [], "face": []}
        self.stats["frames"] += 1
        if "plate" in a.aux or "ocr" in a.aux:
            veh = [b for b in boxes if b[0] in VEHICLE[self.detector]]
            self.stats["vehicle_dets"] += len(veh)
            out["plate"] = self._match(("v", cam), veh, a.plate_min_px, a.plate_attempts, a.plate_retry_frames)
            self.stats["plate_jobs"] += len(out["plate"])
        if "face" in a.aux and cam < int(np.ceil(a.face_cams_frac * ncams)):
            if a.face_mode == "frame":
                out["face"] = [None]
            else:
                per = [b for b in boxes if b[0] in PERSON[self.detector]]
                out["face"] = self._match(("p", cam), per, a.face_min_px, a.plate_attempts, a.plate_retry_frames)
            self.stats["face_jobs"] += len(out["face"])
        return out


def mock_boxes(cam: int, frame_idx: int) -> list:
    """Dev-only fake detections (--mock-dets): 5 vehicles drifting slowly, 1 person; deterministic per camera."""
    rng = random.Random(cam * 7919)
    out = []
    for k in range(5):
        x, y = rng.uniform(50, 450), rng.uniform(150, 450)
        w, h = rng.uniform(80, 160), rng.uniform(60, 120)
        d = frame_idx * rng.uniform(-3, 3)
        out.append((2, x + d, y, x + d + w, y + h))
    out.append((0, 300 + frame_idx, 300, 340 + frame_idx, 400))
    return out


# ------------------------------------------------------------------------------------------------ aux worker processes
def _load_spyre(torch, slug: str, backend: str, x16):
    mdir = HERE / "models" / slug
    w = mdir / "weights_fp16.pt"
    if not w.is_file():
        raise SystemExit(f"weights not found: {w}")
    spec = importlib.util.spec_from_file_location(f"spyre_gen_{slug}", str(mdir / "model.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    model = mod.load_model(weights_path=w, device="cpu").eval()
    for attempt in range(1, 4):
        try:
            torch._dynamo.reset()
            comp = torch.compile(model, backend=backend, dynamic=False)
            with torch.no_grad():
                comp(x16)
            return comp
        except Exception as e:  # noqa: BLE001
            print(f"aux {slug}: compile attempt {attempt}: {str(e).splitlines()[-1][:140]}", file=sys.stderr, flush=True)
            if attempt == 3:
                raise
            time.sleep(3)


def fast_letterbox(img: np.ndarray, size: int, pad: int = 114) -> np.ndarray:
    """uint8 [H,W,3] -> float32 [1,3,size,size] 0..1 (PIL bilinear resize + centred padding). The kit's numpy letterbox costs ~36 ms
    for a small crop, which would make the benchmark itself the bottleneck; a real system resizes in C++/ffmpeg (<=2 ms)."""
    from PIL import Image
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = max(int(round(h * r)), 1), max(int(round(w * r)), 1)
    im = Image.fromarray(img).resize((nw, nh), Image.BILINEAR)
    canvas = np.full((size, size, 3), pad, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = np.asarray(im)
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None].astype(np.float32) * np.float32(1.0 / 255.0))


def _to_list(out) -> list:
    return list(out) if isinstance(out, (tuple, list)) else [out]


def _sample_list(names: tuple, n: int) -> list:
    """Up to n real RGB frames (letterboxed to 640, uint8) spread over the first existing dir of `names`; else one noise frame."""
    from spyre_run_yolo11m_cut import load_image
    for d in names:
        p = HERE / d
        if p.is_dir():
            fs = sorted(x for x in p.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png"))
            if fs:
                pick = [fs[int(i * len(fs) / n)] for i in range(min(n, len(fs)))]
                return [(fast_letterbox(load_image(str(f)), SIZE)[0].transpose(1, 2, 0) * 255.0).astype(np.uint8) for f in pick]
    return [np.random.default_rng(0).integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8)]


def _sample_image(a, names: tuple) -> np.ndarray:
    return _sample_list(names, 3)[1 % len(_sample_list(names, 3))]


def aux_proc(kind: str, a, env: dict, in_q, next_q, res_q, ready, stop, busy, bi: int, crop_q=None):
    """One process = one card = one model. in_q items: (t_enq, cam, payload). Results: (kind, t_enq, t_done, n_jobs) per job."""
    os.environ.update(env)
    wd = Path(f"/tmp/bench_server_cwd_aux_{os.getpid()}_{kind}"); wd.mkdir(parents=True, exist_ok=True); os.chdir(wd)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(a.threads)
    sys.path.insert(0, str(HERE))
    mock = a.mock_device_ms is not None
    batch_n = {"plate": 1, "ocr": a.ocr_batch, "face": 1, "aroface": a.face_batch}[kind]
    torch = comp = None
    sample = None
    cfg = dec = pp = None
    if kind in ("plate", "face"):
        sample = _sample_image(a, ("frames_hoangduc", "frames_hd_full") if kind == "plate" else ("frames_thinklabs", "frames_hoangduc"))
    if not mock:
        import torch
        torch.set_num_threads(a.threads)
        if a.backend == "sendnn":
            import torch_sendnn  # noqa: F401
    from spyre_run_yolo11m_cut import letterbox, postprocess
    if kind == "plate":
        from yolov5_decode import decode_heads as yolov5_decode, load_decode_cfg
        cfg = load_decode_cfg(HERE / "models" / "plate_yolov5n_640")
        psz = cfg["imgsz"]
        if not mock:
            comp = _load_spyre(torch, "plate_yolov5n_640", a.backend, torch.from_numpy(fast_letterbox(sample, psz)).half().contiguous())
    elif kind == "ocr":
        ocr_imgs = np.random.default_rng(1).integers(0, 255, (batch_n, 64, 80, 3), dtype=np.uint8)
        if not mock:
            from spyre_run_plate import preprocess
            from plate_decoder_fast import load_fast_decoder
            dec = load_fast_decoder(HERE)
            x0 = preprocess(torch, ocr_imgs)
            comp = _load_spyre(torch, "plate_ocr_v5_enc", a.backend, x0.half().contiguous())
    elif kind == "face":
        import scrfd_decode
        fsz = a.scrfd_size
        if not mock:
            comp = _load_spyre(torch, f"scrfd_10g_spyre_cut_{fsz}", a.backend, torch.from_numpy(fast_letterbox(sample, fsz)).half().contiguous())
            best, bn = sample, -1                      # use the candidate frame with most faces: the workload (faces -> aroface jobs) is real
            for im in _sample_list(("frames_thinklabs", "frames_hoangduc"), 10):
                with torch.no_grad():
                    hh = [t.detach().to("cpu").float().numpy() for t in _to_list(comp(torch.from_numpy(fast_letterbox(im, fsz)).half().contiguous()))]
                n_ = len(postprocess(scrfd_decode.to_cxcywh_score(*scrfd_decode.decode_heads(hh)[:2]), a.conf_face, a.iou))
                if n_ > bn:
                    best, bn = im, n_
            sample = best
            print(f"aux face: sample frame has {bn} face(s) at conf {a.conf_face} (aroface jobs = faces x {a.aro_per_face_frame} per frame)", flush=True)
    else:
        aro_x = np.random.default_rng(2).standard_normal((batch_n, 3, 112, 112)).astype(np.float32)
        if not mock:
            comp = _load_spyre(torch, "aroface_webface12m", a.backend, torch.from_numpy(aro_x).half().contiguous())
    if not mock:                                                       # warm-up (first calls after compile are slower)
        pass
    ready.put((f"aux_{kind}", bi))
    out, t_flush = [], time.time()
    sz_rng = random.Random(bi)
    while not stop.is_set():
        try:
            first = in_q.get(timeout=0.2)
        except pyqueue.Empty:
            continue
        jobs = [first]
        if batch_n > 1:                                                # micro-batching: wait up to 15 ms for a fuller batch
            t_end = time.time() + a.batch_wait_ms / 1000.0
            while len(jobs) < batch_n:
                rem = t_end - time.time()
                if rem <= 0:
                    break
                try:
                    jobs.append(in_q.get(timeout=rem))
                except pyqueue.Empty:
                    break
        t_dev = 0.0
        if kind == "plate":
            box = jobs[0][2]
            payload = box if isinstance(box, np.ndarray) else None            # real main-stream crop from crop_proc
            if payload is not None:
                box = (0, 0, 1, 1)
            if mock:
                time.sleep(a.mock_device_ms / 1000.0); hit = sz_rng.random() < a.plate_hit
            else:
                if payload is not None:
                    crop = payload
                else:
                    x1, y1, x2, y2 = (int(max(v, 0)) for v in box)
                    mx, my = int((x2 - x1) * 0.04), int((y2 - y1) * 0.04)
                    crop = sample[max(y1 - my, 0):min(y2 + my, SIZE), max(x1 - mx, 0):min(x2 + mx, SIZE)]
                    if crop.shape[0] < 8 or crop.shape[1] < 8:
                        crop = sample[100:260, 100:360]
                x = fast_letterbox(crop, psz)
                t0 = time.time()
                with torch.no_grad():
                    heads = [t.detach().to("cpu").float().numpy() for t in _to_list(comp(torch.from_numpy(x).half().contiguous()))]
                t_dev = time.time() - t0
                d = postprocess(yolov5_decode(heads, cfg), a.conf_plate, a.iou)
                hit = sz_rng.random() < a.plate_hit
            if hit and next_q is not None:
                next_q.put((time.time(), jobs[0][1], None))
        elif kind == "ocr":
            if mock:
                time.sleep(a.mock_device_ms / 1000.0)
            else:
                x = preprocess(torch, ocr_imgs)
                t0 = time.time()
                with torch.no_grad():
                    feat = _to_list(comp(x.half().contiguous()))[0].detach().to("cpu").float()
                t_dev = time.time() - t0
                with torch.no_grad():
                    dec(feat)                                          # CPU attention decoder (real cost, whole batch)
        elif kind == "face":
            nface = 0
            if mock:
                time.sleep(a.mock_device_ms / 1000.0); nface = 2
            else:
                x = fast_letterbox(sample, fsz)
                t0 = time.time()
                with torch.no_grad():
                    heads = [t.detach().to("cpu").float().numpy() for t in _to_list(comp(torch.from_numpy(x).half().contiguous()))]
                t_dev = time.time() - t0
                dd = scrfd_decode.to_cxcywh_score(*scrfd_decode.decode_heads(heads)[:2])
                nface = len(postprocess(dd, a.conf_face, a.iou))
            if next_q is not None:
                for _ in range(nface):
                    if sz_rng.random() < a.aro_per_face_frame:
                        if crop_q is not None:                           # main-stream face crop first (random face-sized box)
                            cx, cy, sz = sz_rng.uniform(80, 560), sz_rng.uniform(80, 560), sz_rng.uniform(28, 60)
                            crop_q.put((time.time(), jobs[0][1], "aroface", (cx - sz / 2, cy - sz / 2, cx + sz / 2, cy + sz / 2)))
                        else:
                            next_q.put((time.time(), jobs[0][1], None))
        else:
            if mock:
                time.sleep(a.mock_device_ms / 1000.0)
            else:
                t0 = time.time()
                with torch.no_grad():
                    _to_list(comp(torch.from_numpy(aro_x).half().contiguous()))[0].detach().to("cpu").float()
                t_dev = time.time() - t0
        t3 = time.time()
        busy[bi] += (a.mock_device_ms / 1000.0) if mock else t_dev
        for j in jobs:
            out.append((kind, j[0], t3, 1))
        if t3 - t_flush > 0.5:
            res_q.put(out); out, t_flush = [], t3
    if out:
        res_q.put(out)


# ------------------------------------------------------------------------------------------------ main-stream crop service
def _ffmpeg_cpu(a, env: dict, args: list) -> float:
    """CPU seconds (user+sys, incl. children threads) of one ffmpeg run, via wait4/rusage."""
    import subprocess
    p = subprocess.Popen([a.ffmpeg, "-v", "error", "-nostdin"] + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    _, _, ru = os.wait4(p.pid, 0)
    try:
        p.wait()
    except ChildProcessError:
        pass
    return ru.ru_utime + ru.ru_stime


def calibrate_main(a, env: dict, info: dict) -> dict:
    """Measure the marginal decode CPU per full-resolution frame (ms) with real ffmpeg, extract pool frames into /dev/shm (.npy),
    and return the info dict extended with f_ms, init_ms, pool paths."""
    import subprocess, tempfile
    f_runs = []
    for _ in range(3):
        c1 = _ffmpeg_cpu(a, env, ["-threads", "1", "-i", a.crop_main, "-frames:v", "1", "-f", "null", "-"])
        c51 = _ffmpeg_cpu(a, env, ["-threads", "1", "-i", a.crop_main, "-frames:v", "51", "-f", "null", "-"])
        f_runs.append(((c51 - c1) / 50.0 * 1000.0, c1 * 1000.0))
    f_ms = sorted(v[0] for v in f_runs)[1]
    init_ms = max(sorted(v[1] for v in f_runs)[1] - f_ms, 0.0)
    d = Path(tempfile.mkdtemp(prefix="bench_main_", dir="/dev/shm" if Path("/dev/shm").is_dir() else None))
    paths = []
    W, H = info["w"], info["h"]
    for k in range(a.crop_pool):
        ss = (k + 0.5) * max(info["dur"] - 1.0, 1.0) / a.crop_pool
        raw = subprocess.run([a.ffmpeg, "-v", "error", "-nostdin", "-ss", f"{ss:.2f}", "-i", a.crop_main, "-frames:v", "1", "-pix_fmt", "rgb24",
                              "-f", "rawvideo", "pipe:1"], capture_output=True, env=env).stdout
        if len(raw) != W * H * 3:
            continue
        path = d / f"f{k}.npy"
        np.save(path, np.frombuffer(raw, np.uint8).reshape(H, W, 3))
        paths.append(str(path))
    if not paths:
        raise SystemExit("could not extract pool frames from --crop-main")
    return dict(info, f_ms=f_ms, init_ms=init_ms, pool=paths, tmpdir=str(d))


def crop_proc(i: int, a, in_q, out_qs: dict, drops, dindex: dict, res_q, ready, stop, busy, bi: int, main_info: dict, busy_raw=None):
    """CPU worker: for each (t_enq, cam, target, box640) job burn the decode CPU of an on-demand main-stream decode, then cut the box
    (mapped from the 640x640 letterboxed detection frame to full resolution) from a real full-res frame. busy[bi] accumulates the burnt
    CPU seconds. Output crop (uint8 HxWx3) goes to out_qs[target]."""
    sys.path.insert(0, str(HERE))
    W, H, fps_clip = main_info["w"], main_info["h"], 25.0
    r = min(SIZE / W, SIZE / H)
    left, top = (SIZE - W * r) / 2, (SIZE - H * r) / 2
    pool = [np.load(pth, mmap_mode="r") for pth in main_info["pool"]]
    f_ms, gop_s = main_info["f_ms"], a.crop_gop_seconds
    rnd = random.Random(1000 + i)
    ready.put((f"crop_{i}", bi))
    out, t_flush = [], time.time()
    while not stop.is_set():
        try:
            t_enq, cam, target, box = in_q.get(timeout=0.2)
        except pyqueue.Empty:
            continue
        x1, y1, x2, y2 = box
        mx, my = (x2 - x1) * 0.06, (y2 - y1) * 0.06
        fx1, fy1 = max(int((x1 - mx - left) / r), 0), max(int((y1 - my - top) / r), 0)
        fx2, fy2 = min(int((x2 + mx - left) / r), W), min(int((y2 + my - top) / r), H)
        if fx2 - fx1 < 16 or fy2 - fy1 < 16:
            continue
        n_frames = 1 if a.crop_mode == "key" else 1 + int(rnd.uniform(0.0, gop_s) * fps_clip)   # frames decoded from the previous keyframe
        cost = n_frames * f_ms / 1000.0
        t_end = time.thread_time() + cost                                                          # burn real CPU time (not wall)
        while time.thread_time() < t_end:
            pass
        crop = np.ascontiguousarray(pool[rnd.randrange(len(pool))][fy1:fy2, fx1:fx2])
        if target == "plate" and max(crop.shape[:2]) > 640:       # shrink here (CPU worker pool) so the single plate process only does letterbox+device
            from PIL import Image
            ch, cw = crop.shape[:2]; rr = 640.0 / max(ch, cw)
            crop = np.asarray(Image.fromarray(crop).resize((max(int(cw * rr), 1), max(int(ch * rr), 1)), Image.BILINEAR))
        t3 = time.time()
        busy[bi] += cost
        if busy_raw is not None:
            busy_raw[0] += n_frames
        q = out_qs[target]
        try:
            n_ = q.qsize()
        except NotImplementedError:
            n_ = 0
        if n_ > a.aux_queue_max:
            drops[dindex[target]] += 1
        else:
            q.put((t3, cam, crop))
        out.append(("crop", t_enq, t3, 1))
        if t3 - t_flush > 0.5:
            res_q.put(out); out, t_flush = [], t3
    if out:
        res_q.put(out)
