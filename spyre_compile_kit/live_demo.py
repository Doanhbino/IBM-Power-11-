#!/usr/bin/env python3
"""Live demo: one camera (RTSP or looped files) -> RT-DETR (people + vehicles) on several Spyre cards, SCRFD (faces) on one card, ByteTrack-style
trackers, and plate reading (vehicle crop from the MAIN stream -> YOLOv5n plate detector -> OCR) -> boxes + a side panel in the browser (MJPEG over
HTTP). Run it on the server and watch it from the dev machine through an ssh tunnel; nothing is exposed to the network (binds 127.0.0.1).

  server  (inside the vllm-spyre container, same mounts as bench_server.py; the RTSP address goes in the environment, not on the command line):
      export RTSP_URL='rtsp://USER:PASS@HOST:PORT/Streaming/Channels/102'     # sub stream; '@' inside the password must be written %40
      # main stream for the plate crops: RTSP_MAIN_URL, or derived from RTSP_URL by /Channels/102 -> /Channels/101
      ORT_SITE=/opt/ortsite python3 live_demo.py --ffmpeg /opt/ffenv/bin/ffmpeg --ffmpeg-libs /opt/ffenv/lib --line 0.2,0.5,0.95,0.5
  dev     (separate terminal):   ssh -L 8080:localhost:8080 root@SERVER     then open  http://localhost:8080
  cards (one model per card): RT-DETR --det-cards 0,2,3 | SCRFD --face-card 1 | plate detector --plate-card 4 | OCR --ocr-card 5
  no camera:  --video clip.mp4 [--video-main main.mp4]      dev test without Spyre:  --cpu (people + vehicles + faces only, ~1-2 s/frame)

Not in the demo: face identity (aroface), vehicle colour / make. The plate OCR gives class ids; without the model's character table (--charset) the
ids are shown as numbers. Faces are searched on the whole sub-stream frame (SCRFD at --scrfd-size), so very small faces are missed."""
from __future__ import annotations

import argparse, json, multiprocessing as mp, os, queue as pyqueue, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PERSON = 0
VEHICLE = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
PLATE_VEHICLES = {2, 3, 5, 7}                  # classes whose plate is read
CARDS = ["0484:80:00.0", "0483:70:00.0", "0482:60:00.0", "0481:50:00.0", "0485:90:00.0", "0486:a0:00.0", "0182:60:00.0", "0181:50:00.0"]


def unletter(v, size, h, w):
    """640-style letterbox coordinates -> frame pixels. v = array [...,4] x1,y1,x2,y2 in the letterboxed image."""
    r = min(size / h, size / w)
    nh, nw = max(int(round(h * r)), 1), max(int(round(w * r)), 1)
    top, left = (size - nh) // 2, (size - nw) // 2
    v = np.asarray(v, dtype=np.float32).reshape(-1, 4).copy()
    v[:, [0, 2]] = np.clip((v[:, [0, 2]] - left) / r, 0, w)
    v[:, [1, 3]] = np.clip((v[:, [1, 3]] - top) / r, 0, h)
    return v


# ------------------------------------------------------------------------------------------------------------ workers
def _setup_proc(card: int, name: str, cpu: bool, threads: int):
    if not cpu:
        from bench_server import card_env
        os.environ.update(card_env(CARDS[card]))
    wd = Path(f"/tmp/live_demo_cwd_{os.getpid()}_{name}"); wd.mkdir(parents=True, exist_ok=True); os.chdir(wd)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(threads)
    ort_site = os.environ.get("ORT_SITE")
    if ort_site and ort_site not in sys.path:
        sys.path.append(ort_site)
    import torch
    torch.set_num_threads(threads)
    if not cpu:
        import torch_sendnn  # noqa: F401
    return torch


def det_worker(a, card, in_q, out_q, ready):
    from bench_aux import fast_letterbox
    torch = _setup_proc(card, "det", a.cpu, a.det_threads)
    import onnxruntime as ort
    import onnx_torch
    from spyre_run_rtdetr import FEATS, SLUG, Pipe, dets as rt_dets
    mdir = HERE / "models" / SLUG
    so = ort.SessionOptions(); so.intra_op_num_threads = a.dec_threads; so.inter_op_num_threads = 1
    dec = ort.InferenceSession(str(mdir / a.decoder_onnx), so, providers=["CPUExecutionProvider"])
    if a.cpu:
        enc = onnx_torch.load_graph(mdir, "cpu", mdir / "weights_fp16.pt").float().eval()
        def encode(x):
            with torch.no_grad():
                return [t.numpy() for t in enc(torch.from_numpy(x))]
    else:
        pipe = Pipe(torch, onnx_torch, mdir, argparse.Namespace(backend="sendnn"))
        def encode(x):
            with torch.no_grad():
                return pipe(torch.from_numpy(x).half().contiguous())
    x0 = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
    for _ in range(2):
        dec.run(None, dict(zip(FEATS, encode(x0))))
    ready.put(f"det{card}")
    while True:
        item = in_q.get()
        if item is None:
            return
        seq, frame = item
        t0 = time.time()
        x = fast_letterbox(frame, 640)
        feats = encode(x)
        t1 = time.time()
        logits, boxes = dec.run(None, dict(zip(FEATS, feats)))
        found = rt_dets(logits, boxes, a.det_low)                     # (cls, score, [cx, cy, w, h] normalised to the 640 input)
        t2 = time.time()
        res = []
        if found:
            b = np.array([f[2] for f in found], dtype=np.float32) * 640
            xyxy = unletter(np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1), 640, *frame.shape[:2])
            res = [(int(f[0]), float(f[1]), *map(float, bb)) for f, bb in zip(found, xyxy) if int(f[0]) == PERSON or int(f[0]) in VEHICLE]
        out_q.put(("det", seq, res, {"encoder_ms": (t1 - t0) * 1000, "decoder_ms": (t2 - t1) * 1000}))


def face_worker(a, in_q, out_q, ready):
    from bench_aux import _load_spyre, fast_letterbox, _to_list
    torch = _setup_proc(a.face_card, "face", a.cpu, a.det_threads)
    import scrfd_decode
    from spyre_run_yolo11m_cut import postprocess
    fsz = a.scrfd_size
    slug = f"scrfd_10g_spyre_cut_{fsz}"
    x0 = torch.from_numpy(np.random.default_rng(1).random((1, 3, fsz, fsz), dtype=np.float32))
    if a.cpu:
        import importlib.util
        mdir = HERE / "models" / slug
        spec = importlib.util.spec_from_file_location("scrfd_model", str(mdir / "model.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        model = mod.load_model(weights_path=mdir / "weights_fp16.pt", device="cpu").float().eval()
        def run(x):
            with torch.no_grad():
                return [t.detach().float().numpy() for t in _to_list(model(torch.from_numpy(x)))]
    else:
        comp = _load_spyre(torch, slug, "sendnn", x0.half().contiguous())
        def run(x):
            with torch.no_grad():
                return [t.detach().to("cpu").float().numpy() for t in _to_list(comp(torch.from_numpy(x).half().contiguous()))]
    ready.put("face")
    while True:
        item = in_q.get()
        if item is None:
            return
        seq, frame = item
        t0 = time.time()
        heads = run(fast_letterbox(frame, fsz))
        dd = scrfd_decode.to_cxcywh_score(*scrfd_decode.decode_heads(heads)[:2])
        rows = postprocess(dd, a.face_conf, 0.4)
        faces = []
        if len(rows):
            xyxy = unletter(rows[:, :4], fsz, *frame.shape[:2])
            faces = [(float(r[4]), *map(float, bb)) for r, bb in zip(rows, xyxy)]
        out_q.put(("face", seq, faces, {"face_ms": (time.time() - t0) * 1000}))


def plate_worker(a, in_q, ocr_q, out_q, ready):
    """vehicle crop (from the MAIN stream) -> plate detector (YOLOv5n) -> plate image -> OCR worker. No plate found: tells the main loop."""
    from bench_aux import _load_spyre, fast_letterbox, _to_list
    torch = _setup_proc(a.plate_card, "plate", False, 2)
    from yolov5_decode import decode_heads, load_decode_cfg
    from spyre_run_yolo11m_cut import postprocess
    from PIL import Image
    cfg = load_decode_cfg(HERE / "models" / "plate_yolov5n_640")
    psz = cfg["imgsz"]
    comp = _load_spyre(torch, "plate_yolov5n_640", "sendnn", torch.from_numpy(fast_letterbox(np.zeros((300, 400, 3), np.uint8), psz)).half().contiguous())
    ready.put("plate")
    while True:
        item = in_q.get()
        if item is None:
            return
        tid, crop = item
        t0 = time.time()
        with torch.no_grad():
            heads = [t.detach().to("cpu").float().numpy() for t in _to_list(comp(torch.from_numpy(fast_letterbox(crop, psz)).half().contiguous()))]
        rows = postprocess(decode_heads(heads, cfg), a.conf_plate, 0.45)
        rows = rows[rows[:, 5] == 0]                                  # class 0 = plate (1/2 = helmet / no helmet)
        if not len(rows):
            out_q.put(("ocr", tid, None, {"plate_ms": (time.time() - t0) * 1000})); continue
        r = rows[0]
        x1, y1, x2, y2 = unletter(r[:4], psz, *crop.shape[:2])[0]
        mx, my = (x2 - x1) * 0.08, (y2 - y1) * 0.12
        x1, y1, x2, y2 = int(max(x1 - mx, 0)), int(max(y1 - my, 0)), int(min(x2 + mx, crop.shape[1])), int(min(y2 + my, crop.shape[0]))
        if x2 - x1 < a.plate_min_w or y2 - y1 < 4:                    # plate too small in the main stream to be readable
            out_q.put(("ocr", tid, None, {})); continue
        img = np.asarray(Image.fromarray(np.ascontiguousarray(crop[y1:y2, x1:x2])).resize((80, 64), Image.BILINEAR), dtype=np.uint8)
        ocr_q.put((tid, img, float(r[4])))
        out_q.put(("plate_ms", tid, None, {"plate_ms": (time.time() - t0) * 1000}))


def ocr_worker(a, in_q, out_q, ready):
    """plate images -> CNN encoder on Spyre (static batch, padded) -> attention decoder on CPU -> class ids + confidence."""
    from bench_aux import _load_spyre, _to_list
    torch = _setup_proc(a.ocr_card, "ocr", False, 2)
    from spyre_run_plate import preprocess
    from plate_decoder_fast import load_fast_decoder
    dec = load_fast_decoder(HERE)
    B = a.ocr_batch
    comp = _load_spyre(torch, "plate_ocr_v5_enc", "sendnn", preprocess(torch, np.zeros((B, 64, 80, 3), np.uint8)).half().contiguous())
    ready.put("ocr")
    while True:
        first = in_q.get()
        if first is None:
            return
        jobs, t_end = [first], time.time() + 0.015                    # micro-batch: wait up to 15 ms for more plates
        while len(jobs) < B:
            rem = t_end - time.time()
            if rem <= 0:
                break
            try:
                jobs.append(in_q.get(timeout=rem))
            except pyqueue.Empty:
                break
        t0 = time.time()
        imgs = np.stack([j[1] for j in jobs] + [jobs[-1][1]] * (B - len(jobs)))
        with torch.no_grad():
            feat = _to_list(comp(preprocess(torch, imgs).half().contiguous()))[0].detach().to("cpu").float()
            classes, scores, _ = dec(feat)
        ms = (time.time() - t0) * 1000
        for k, j in enumerate(jobs):
            keep = [i for i, v in enumerate(classes[k].tolist()) if v != 32]            # class 32 = padding
            ids = [int(classes[k][i]) for i in keep]
            conf = float(np.mean([float(scores[k][i]) for i in keep])) if keep else 0.0
            out_q.put(("ocr", j[0], (ids, conf, j[2]), {"ocr_ms": ms, "ocr_batch": len(jobs)}))


# -------------------------------------------------------------------------------------------------------------- tracker
try:
    from scipy.optimize import linear_sum_assignment as _lsa
except Exception:  # noqa: BLE001
    _lsa = None


def _assign(cost, thr):
    """min-cost assignment on a cost matrix (1 - IoU); pairs with cost > thr are rejected. scipy if present, else greedy."""
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    if _lsa is not None:
        r, c = _lsa(cost)
        pairs = [(i, j) for i, j in zip(r, c) if cost[i, j] <= thr]
    else:
        pairs, used_r, used_c = [], set(), set()
        for i, j in sorted(np.ndindex(*cost.shape), key=lambda ij: cost[ij]):
            if cost[i, j] > thr:
                break
            if i not in used_r and j not in used_c:
                pairs.append((i, j)); used_r.add(i); used_c.add(j)
    mr, mc = {i for i, _ in pairs}, {j for _, j in pairs}
    return pairs, [i for i in range(cost.shape[0]) if i not in mr], [j for j in range(cost.shape[1]) if j not in mc]


def _iou_matrix(a, b):
    a, b = np.asarray(a, np.float32).reshape(-1, 4), np.asarray(b, np.float32).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    i = iw * ih
    return i / np.maximum((a[:, 2] - a[:, 0])[:, None] * (a[:, 3] - a[:, 1])[:, None] + ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None] - i, 1e-9)


class _KF:
    """Constant-velocity Kalman filter on (cx, cy, aspect w/h, h), as in ByteTrack."""
    wp, wv = 1 / 20, 1 / 160

    def __init__(self):
        self.F = np.eye(8); self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)

    def initiate(self, z):
        h = z[3]
        std = [2 * self.wp * h, 2 * self.wp * h, 1e-2, 2 * self.wp * h, 10 * self.wv * h, 10 * self.wv * h, 1e-5, 10 * self.wv * h]
        return np.r_[z, np.zeros(4)], np.diag(np.square(std))

    def predict(self, m, P):
        h = m[3]
        q = np.diag(np.square([self.wp * h, self.wp * h, 1e-2, self.wp * h, self.wv * h, self.wv * h, 1e-5, self.wv * h]))
        return self.F @ m, self.F @ P @ self.F.T + q

    def update(self, m, P, z):
        h = m[3]
        R = np.diag(np.square([self.wp * h, self.wp * h, 1e-1, self.wp * h]))
        S = self.H @ P @ self.H.T + R
        K = P @ self.H.T @ np.linalg.inv(S)
        return m + K @ (z - self.H @ m), P - K @ S @ K.T


def _to_z(b):
    w, h = b[2] - b[0], max(b[3] - b[1], 1e-3)
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, w / h, h])


def _to_box(m):
    w = m[2] * m[3]
    return (m[0] - w / 2, m[1] - m[3] / 2, m[0] + w / 2, m[1] + m[3] / 2)


class Tracker:
    """ByteTrack-style people tracker: Kalman prediction, two-stage association (confident detections first, then low-score ones are
    allowed to keep an existing track alive), tracks kept `lost_s` seconds through occlusion. A new track needs a confident detection
    (>= new_score) and `confirm` hits before it gets an ID on screen and counts in `unique`. Optional counting line (frame fractions
    x1,y1,x2,y2): a confirmed track whose foot point crosses the segment counts as 'in' (left -> right of the line direction) or 'out'."""

    def __init__(self, high=0.5, low=0.25, new_score=0.6, confirm=3, lost_s=2.0, match_iou=0.3, line=None, size=(1280, 720)):
        self.kf, self.t, self.next, self.unique = _KF(), [], 1, 0
        self.high, self.low, self.new_score, self.confirm, self.lost_s, self.match_iou = high, low, new_score, confirm, lost_s, match_iou
        self.line = None if line is None else (line[0] * size[0], line[1] * size[1], line[2] * size[0], line[3] * size[1])
        self.n_in = self.n_out = 0
        self.closed = self.short = 0; self.life_sum = 0.0            # confirmed tracks that ended: how many, how many lived < 1 s, total life (s)

    def life_stats(self):
        return {"closed": self.closed, "mean_life_s": round(self.life_sum / max(self.closed, 1), 2), "short_lt1s": round(self.short / max(self.closed, 1), 2)}

    def _cross(self, p0, p1):
        """+1 / -1 when the step p0 -> p1 crosses the counting segment (sign = side it ends on), else 0."""
        (x1, y1, x2, y2), side = self.line, None
        def side(p):
            return (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)
        s0, s1 = side(p0), side(p1)
        if s0 * s1 >= 0:
            return 0
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        d0 = dx * (y1 - p0[1]) - dy * (x1 - p0[0])                  # are the line's end points on opposite sides of the step?
        d1 = dx * (y2 - p0[1]) - dy * (x2 - p0[0])
        if d0 * d1 > 0:
            return 0
        return 1 if s1 > 0 else -1

    def update(self, dets, now):
        """dets: [(score, (x1,y1,x2,y2)[, label])]. Returns [(id, box, True, label)] for the confirmed tracks seen in this frame."""
        for tr in self.t:
            tr["m"], tr["P"] = self.kf.predict(tr["m"], tr["P"])
        hi = [d for d in dets if d[0] >= self.high]
        lo = [d for d in dets if self.low <= d[0] < self.high]
        pbox = [_to_box(tr["m"]) for tr in self.t]
        matched = set()
        pairs, ut, uh = _assign(1 - _iou_matrix(pbox, [d[1] for d in hi]), 1 - self.match_iou)
        for ti, di in pairs:
            self._hit(self.t[ti], hi[di], now); matched.add(ti)
        rest = [ti for ti in ut if self.t[ti]["miss"] == 0]          # only tracks that were visible last frame may be rescued by low scores
        pairs2, _, _ = _assign(1 - _iou_matrix([pbox[ti] for ti in rest], [d[1] for d in lo]), 0.5)
        for ri, di in pairs2:
            self._hit(self.t[rest[ri]], lo[di], now); matched.add(rest[ri])
        for di in uh:
            if hi[di][0] >= self.new_score:
                m, P = self.kf.initiate(_to_z(hi[di][1]))
                self.t.append({"id": self.next, "m": m, "P": P, "hits": 1, "miss": 0, "t_seen": now, "born": now, "ok": False, "foot": None, "label": hi[di][2] if len(hi[di]) > 2 else None}); self.next += 1
        out = []
        for ti, tr in enumerate(self.t):
            if ti not in matched and tr["t_seen"] != now:
                tr["miss"] += 1
        keep = []
        for tr in self.t:
            dead = (not tr["ok"] and tr["miss"] > 0) or (now - tr["t_seen"] > self.lost_s)
            if dead:
                if tr["ok"]:
                    life = tr["t_seen"] - tr["born"]
                    self.closed += 1; self.life_sum += life; self.short += life < 1.0
                continue
            keep.append(tr)
            if tr["t_seen"] == now and tr["ok"]:
                out.append((tr["id"], _to_box(tr["m"]), True, tr["label"]))
        self.t = keep
        return out

    def _hit(self, tr, det, now):
        tr["m"], tr["P"] = self.kf.update(tr["m"], tr["P"], _to_z(det[1]))
        tr["hits"] += 1; tr["miss"] = 0; tr["t_seen"] = now
        if len(det) > 2:
            tr["label"] = det[2]
        if not tr["ok"] and tr["hits"] >= self.confirm:
            tr["ok"] = True; self.unique += 1
        if tr["ok"] and self.line is not None:
            b = _to_box(tr["m"]); foot = ((b[0] + b[2]) / 2, b[3])
            if tr["foot"] is not None:
                c = self._cross(tr["foot"], foot)
                self.n_in += c > 0; self.n_out += c < 0
            tr["foot"] = foot


# --------------------------------------------------------------------------------------------------------------- video
class Reader(threading.Thread):
    """ffmpeg -> latest RGB frame only (old frames are dropped so the picture never lags behind the camera)."""

    def __init__(self, a, src, video=None, fps=None, width=None, height=None):
        super().__init__(daemon=True)
        self.a, self.src, self.lock, self.cv = a, src, threading.Lock(), threading.Condition()
        self.video = video if video is not None else a.video
        self.fps = a.fps if fps is None else fps
        self.w, self.h = width or a.width, height or a.height
        self.ring = []                                              # last few (t_capture, frame), for the main-stream crops
        self.frame, self.t_cap, self.n, self.stop = None, 0.0, 0, False
        self.proc = None

    def cmd(self):
        a = self.a
        c = [a.ffmpeg, "-v", "error", "-nostdin"]
        if self.video:
            c += ["-re", "-stream_loop", "-1", "-i", self.video]
        else:
            c += ["-rtsp_transport", "tcp", "-i", self.src]
        vf = (f"fps={self.fps}," if self.fps > 0 else "") + f"scale={self.w}:{self.h}"       # fps 0 = every frame the camera sends
        return c + ["-an", "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]

    def run(self):
        a, size = self.a, self.w * self.h * 3
        env = dict(os.environ)
        if a.ffmpeg_libs:
            env["LD_LIBRARY_PATH"] = a.ffmpeg_libs + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        while not self.stop:
            self.proc = subprocess.Popen(self.cmd(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0, env=env)
            while not self.stop:
                buf = bytearray()
                while len(buf) < size:
                    chunk = self.proc.stdout.read(size - len(buf))
                    if not chunk:
                        break
                    buf += chunk
                if len(buf) < size:
                    break
                with self.cv:
                    self.frame, self.t_cap, self.n = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3), time.time(), self.n + 1
                    self.ring = (self.ring + [(self.t_cap, self.frame)])[-4:]
                    self.cv.notify_all()
            self.proc.kill(); self.proc.wait()
            if not self.stop:
                print("video source ended / lost, reconnecting in 3 s", flush=True); time.sleep(3)

    def nearest(self, t):
        with self.cv:
            return min(self.ring, key=lambda x: abs(x[0] - t), default=None)

    def get(self, last_n, timeout=10.0):
        with self.cv:
            if not self.cv.wait_for(lambda: self.n > last_n, timeout):
                return None
            return self.frame.copy(), self.t_cap, self.n


# ---------------------------------------------------------------------------------------------------------------- HTTP
class Hub:
    def __init__(self):
        self.cv, self.jpg, self.n, self.stats = threading.Condition(), None, 0, {}

    def publish(self, jpg, stats):
        with self.cv:
            self.jpg, self.n, self.stats = jpg, self.n + 1, stats
            self.cv.notify_all()


def make_handler(hub):
    page = r"""<!doctype html><meta charset=utf-8><title>Power11 + Spyre live</title>
<style>
 body{margin:0;background:#111;color:#ddd;font:14px/1.35 sans-serif;display:flex;height:100vh}
 #v{flex:1;display:flex;align-items:center;justify-content:center;min-width:0;background:#000}
 #v img{max-width:100%;max-height:100vh;display:block}
 #p{width:340px;padding:10px;overflow:auto;background:#1b1b1b;box-sizing:border-box}
 .c{background:#262626;border-radius:6px;padding:8px 10px;margin-bottom:8px;border-left:5px solid var(--k)}
 .c b{font-size:26px;color:#fff} .c small{color:#999} .r{display:flex;justify-content:space-between;align-items:baseline}
 table{width:100%;border-collapse:collapse} td,th{padding:3px 4px;text-align:left;border-bottom:1px solid #333}
 .pl{font:bold 15px monospace;background:#ffd200;color:#000;padding:1px 5px;border-radius:3px}
 h3{margin:10px 0 4px;font-size:13px;color:#aaa;font-weight:600} #t{font:12px monospace;color:#888}
</style>
<div id=v><img src=/stream></div>
<div id=p>
 <div class=c style="--k:#00dc00"><div class=r><span>Người</span><b id=pn>0</b></div><small>đã theo dõi <span id=pt>0</span> | vào <span id=pi>0</span> ra <span id=po>0</span></small></div>
 <div class=c style="--k:#3c8cff"><div class=r><span>Xe</span><b id=vn>0</b></div><small>đã theo dõi <span id=vt>0</span> | vào <span id=vi>0</span> ra <span id=vo>0</span></small></div>
 <div class=c style="--k:#ff3c3c"><div class=r><span>Mặt</span><b id=fn>0</b></div><small>trong khung hiện tại</small></div>
 <div class=c style="--k:#ffd200"><div class=r><span>Biển số</span><b id=bn>0</b></div><small>xe đã đọc được biển (độ tin cậy ≥ ngưỡng)</small></div>
 <h3>Biển số gần đây</h3><table id=pl><tbody></tbody></table>
 <h3>Hệ thống</h3><div id=t></div>
</div>
<script>
const $=i=>document.getElementById(i);
function tick(){fetch('/stats').then(r=>r.json()).then(j=>{
 $('pn').textContent=j.people_now??0;$('pt').textContent=j.people_tracks??0;$('pi').textContent=j.line_in??0;$('po').textContent=j.line_out??0;
 $('vn').textContent=j.vehicles_now??0;$('vt').textContent=j.vehicle_tracks??0;$('vi').textContent=j.vehicle_in??0;$('vo').textContent=j.vehicle_out??0;
 $('fn').textContent=j.faces_now??0;$('bn').textContent=j.plates_read??0;
 const tb=$('pl').querySelector('tbody');tb.innerHTML='';
 (j.recent_plates||[]).forEach(p=>{const r=tb.insertRow();r.innerHTML='<td><span class=pl>'+p.text+'</span></td><td>'+p.label+' #'+p.id+'</td><td>'+p.conf.toFixed(2)+'</td>'});
 $('t').textContent=Object.entries(j).filter(([k])=>/(fps|_ms|cards)/.test(k)).map(([k,v])=>k+': '+v).join('\n');
 $('t').style.whiteSpace='pre';
}).catch(()=>{})}
setInterval(tick,500);tick();
</script>""".encode()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/":
                self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(page)
            elif self.path == "/stats":
                body = json.dumps(hub.stats).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame"); self.end_headers()
                last = 0
                try:
                    while True:
                        with hub.cv:
                            if not hub.cv.wait_for(lambda: hub.n > last, 15):
                                continue
                            jpg, last = hub.jpg, hub.n
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self.send_response(404); self.end_headers()
    return H


# ----------------------------------------------------------------------------------------------------------------- draw
def draw(frame, persons, vehicles, faces, hud, line=None):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.load_default(size=16)
    except TypeError:
        font = ImageFont.load_default()
    for tid, b, ok, label in persons:
        col = (0, 220, 0) if ok else (140, 140, 140)
        d.rectangle(b, outline=col, width=2); d.text((b[0] + 3, max(b[1] - 18, 0)), f"{label} #{tid}", fill=col, font=font)
    for tid, b, ok, label, plate in vehicles:
        d.rectangle(b, outline=(60, 140, 255), width=2); d.text((b[0] + 3, max(b[1] - 18, 0)), f"{label} #{tid}", fill=(60, 140, 255), font=font)
        if plate:
            tw = 9 * len(plate) + 8
            d.rectangle((b[0], b[3], b[0] + tw, b[3] + 20), fill=(255, 210, 0)); d.text((b[0] + 4, b[3] + 1), plate, fill=(0, 0, 0), font=font)
    for s, x1, y1, x2, y2 in faces:
        d.rectangle((x1, y1, x2, y2), outline=(255, 60, 60), width=2); d.text((x1, max(y1 - 16, 0)), f"face {s:.2f}", fill=(255, 60, 60), font=font)
    if line:
        d.line(line, fill=(255, 220, 0), width=3)
        dx, dy = line[2] - line[0], line[3] - line[1]
        n = max((dx * dx + dy * dy) ** 0.5, 1.0)
        mx, my = (line[0] + line[2]) / 2, (line[1] + line[3]) / 2
        nx, ny = -dy / n, dx / n                                   # "in" = crossing towards this side
        d.line((mx, my, mx + nx * 60, my + ny * 60), fill=(255, 220, 0), width=3)
        d.text((mx + nx * 66, my + ny * 66), "IN", fill=(255, 220, 0), font=font)
    y = 4
    for txt in hud:
        d.rectangle((2, y, 2 + 9 * len(txt), y + 20), fill=(0, 0, 0)); d.text((6, y + 1), txt, fill=(255, 255, 255), font=font); y += 22
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rtsp", default=None, help="RTSP URL (prefer the RTSP_URL environment variable: a command line is visible in `ps`)")
    ap.add_argument("--video", default=None, help="looped file instead of a camera")
    ap.add_argument("--fps", type=float, default=0.0, help="frames per second taken from the camera; 0 = no limit (every frame, camera sends 22-25)"); ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--port", type=int, default=8080); ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--cpu", action="store_true", help="dev test without Spyre: FP32 on CPU")
    ap.add_argument("--det-cards", default="0,2,3", help="comma list of card indexes running RT-DETR in parallel (frames go round-robin), e.g. 0,2,3"); ap.add_argument("--face-card", type=int, default=1)
    ap.add_argument("--no-face", action="store_true")
    ap.add_argument("--det-low", type=float, default=0.25, help="lowest RT-DETR score kept (tracker uses low scores to keep existing tracks)")
    ap.add_argument("--line", default=None, help="counting line as frame fractions x1,y1,x2,y2 (e.g. 0.3,0.6,0.9,0.6); crossings counted in/out")
    ap.add_argument("--lost-s", type=float, default=2.0, help="seconds a track survives without a detection (occlusion)")
    ap.add_argument("--conf", type=float, default=0.5); ap.add_argument("--face-conf", type=float, default=0.5)
    ap.add_argument("--scrfd-size", type=int, default=512)
    ap.add_argument("--decoder-onnx", default="decoder_cut_q300_r.onnx"); ap.add_argument("--dec-threads", type=int, default=4)
    ap.add_argument("--det-threads", type=int, default=4)
    ap.add_argument("--ffmpeg", default="ffmpeg"); ap.add_argument("--ffmpeg-libs", default=None)
    ap.add_argument("--seconds", type=float, default=0, help="stop after N s (0 = run until Ctrl-C)")
    ap.add_argument("--save-jpg", default=None, help="write the last published frame here on exit (for tests)")
    ap.add_argument("--ready-timeout", type=float, default=900)
    ap.add_argument("--no-plate", action="store_true", help="vehicles only, no plate reading")
    ap.add_argument("--rtsp-main", default=None, help="main-stream RTSP (plates are cut from it); default: RTSP_MAIN_URL, else RTSP_URL with /Channels/102 -> /101")
    ap.add_argument("--video-main", default=None, help="file used as the main stream when --video is used")
    ap.add_argument("--main-width", type=int, default=2688, help="max width of the main-stream frames kept for plate crops")
    ap.add_argument("--main-fps", type=float, default=8.0, help="main-stream frames per second decoded for crops (0 = all)")
    ap.add_argument("--plate-card", type=int, default=4); ap.add_argument("--ocr-card", type=int, default=5)
    ap.add_argument("--plate-attempts", type=int, default=4, help="plate reads tried per vehicle track")
    ap.add_argument("--plate-retry-s", type=float, default=0.5, help="min seconds between two attempts on the same vehicle")
    ap.add_argument("--plate-min-px", type=float, default=70, help="vehicle box height (px in the display frame) needed to try a plate")
    ap.add_argument("--plate-done-conf", type=float, default=0.9, help="stop retrying a vehicle once its OCR confidence reaches this")
    ap.add_argument("--plate-min-w", type=int, default=36, help="smallest plate width (px of the main stream) sent to OCR")
    ap.add_argument("--plate-show-conf", type=float, default=0.6, help="OCR confidence needed before a plate is shown / counted")
    ap.add_argument("--conf-plate", type=float, default=0.25); ap.add_argument("--ocr-batch", type=int, default=32)
    ap.add_argument("--charset", default=None, help="string whose character i is OCR class id i (class 32 = padding); without it ids are shown")
    a = ap.parse_args()
    src = a.rtsp or os.environ.get("RTSP_URL")
    if not a.video and not src:
        raise SystemExit("give --video FILE, or an RTSP address in the RTSP_URL environment variable")
    dcards = [int(x) for x in a.det_cards.split(",")]
    if not a.no_face and a.face_card in dcards:
        raise SystemExit("--face-card must not be one of --det-cards (one model per card)")
    main_src = a.rtsp_main or os.environ.get("RTSP_MAIN_URL") or (src[:-3] + "101" if src and src.rstrip().endswith("/Channels/102") else None)
    plate_on = not a.no_plate and not a.cpu and (bool(main_src) if not a.video else bool(a.video_main))
    if not a.no_plate and not plate_on:
        print("plates disabled: " + ("--cpu has no plate models" if a.cpu else "no main-stream source (set RTSP_MAIN_URL / --rtsp-main / --video-main)"), flush=True)
    used = dcards + ([] if a.no_face else [a.face_card]) + ([a.plate_card, a.ocr_card] if plate_on else [])
    if len(set(used)) != len(used) or max(used) >= len(CARDS):
        raise SystemExit(f"each model needs its own card (0-{len(CARDS) - 1}); got {used}")
    ctx = mp.get_context("spawn")
    ready = ctx.Queue(); res_q = ctx.Queue()
    plate_q, ocr_q = ctx.Queue(maxsize=8), ctx.Queue(maxsize=64)
    det_qs = [ctx.Queue(maxsize=4) for _ in dcards]; face_q = ctx.Queue(maxsize=4)
    workers = [ctx.Process(target=det_worker, args=(a, c, q, res_q, ready), daemon=True) for c, q in zip(dcards, det_qs)]
    if not a.no_face:
        workers.append(ctx.Process(target=face_worker, args=(a, face_q, res_q, ready), daemon=True))
    if plate_on:
        workers += [ctx.Process(target=plate_worker, args=(a, plate_q, ocr_q, res_q, ready), daemon=True),
                    ctx.Process(target=ocr_worker, args=(a, ocr_q, res_q, ready), daemon=True)]
    for w in workers:
        w.start(); time.sleep(1.0)
    t_w, up = time.time(), set()
    print(f"loading models ({'CPU FP32' if a.cpu else 'Spyre RT-DETR cards ' + ', '.join(CARDS[c] for c in dcards) + (', SCRFD ' + CARDS[a.face_card] if not a.no_face else '') + (', plate ' + CARDS[a.plate_card] + ', OCR ' + CARDS[a.ocr_card] if plate_on else '')}) ...", flush=True)
    while len(up) < len(workers):
        try:
            up.add(ready.get(timeout=2))
        except pyqueue.Empty:
            if any(not w.is_alive() for w in workers) or time.time() - t_w > a.ready_timeout:
                raise SystemExit("a worker died or timed out while loading")
    print("models ready", flush=True)
    hub = Hub()
    srv = ThreadingHTTPServer((a.bind, a.port), make_handler(hub)); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"serving http://{a.bind}:{a.port}  (from the dev machine: ssh -L {a.port}:localhost:{a.port} USER@SERVER)", flush=True)
    rd = Reader(a, src); rd.start()
    rdm = None
    if plate_on:                                                   # main stream: only to cut vehicle crops for the plate reader
        if a.video:
            mw, mh, mvideo = a.main_width, 0, a.video_main
        else:
            mvideo = None
        pr = subprocess.run([str(Path(a.ffmpeg).with_name("ffprobe")) if Path(a.ffmpeg).name == "ffmpeg" else "ffprobe", "-v", "error", "-select_streams", "v:0",
                             "-show_entries", "stream=width,height", "-of", "csv=p=0", *([] if a.video else ["-rtsp_transport", "tcp"]), mvideo or main_src],
                            capture_output=True, text=True, timeout=60, env={**os.environ, **({"LD_LIBRARY_PATH": a.ffmpeg_libs} if a.ffmpeg_libs else {})})
        try:
            ow, oh = (int(v) for v in pr.stdout.strip().split(",")[:2])
        except ValueError:
            raise SystemExit("cannot read the main stream size (ffprobe): " + pr.stderr.strip()[-200:])
        mw = min(ow, a.main_width) // 2 * 2
        mh = int(round(mw * oh / ow)) // 2 * 2
        print(f"main stream {ow}x{oh} -> crops from {mw}x{mh} frames at {a.main_fps:g} fps", flush=True)
        rdm = Reader(a, main_src, video=mvideo, fps=a.main_fps, width=mw, height=mh); rdm.start()
    line = [float(v) for v in a.line.split(",")] if a.line else None
    trk_p = Tracker(high=a.conf, low=a.det_low, lost_s=a.lost_s, line=line, size=(a.width, a.height))
    trk_v = Tracker(high=a.conf, low=a.det_low, lost_s=a.lost_s, line=line, size=(a.width, a.height))
    plates, n_read, tm_aux, plate_ok = {}, 0, {}, set()                            # vehicle track id -> {"att","t","inflight","ids","conf"}
    def plate_text(ids):
        return "".join(a.charset[i] if i < len(a.charset) else "?" for i in ids) if a.charset else "-".join(str(i) for i in ids)
    last_n, seq, nxt, t_start, lat = 0, 0, 1, time.time(), []
    fps_hist, jpg = [], None
    window = 2 * len(dcards)                                     # frames in flight; more = higher throughput, more latency
    pending = {}                                                 # seq -> {"frame", "t_cap", "det", "face", "tm", "need"}
    nparts = 1 if a.no_face else 2
    try:
        while not (a.seconds and time.time() - t_start > a.seconds):
            if len(pending) < window:                            # take the newest frame only (never a backlog)
                got = rd.get(last_n, 0.02)
                if got is not None:
                    frame, t_cap, last_n = got
                    seq += 1
                    pending[seq] = {"frame": frame, "t_cap": t_cap, "det": None, "face": [], "tm": {}, "need": nparts}
                    det_qs[seq % len(dcards)].put((seq, frame))
                    if not a.no_face:
                        face_q.put((seq, frame))
            try:
                kind, sq, r, t = res_q.get(timeout=0.005 if len(pending) < window else 0.05)
                e = None if kind in ("ocr", "plate_ms") else pending.get(sq)     # plate / OCR messages carry a vehicle track id, not a frame number
                if kind in ("ocr", "plate_ms"):
                    tm_aux.update(t)
                    if kind == "ocr" and sq in plates:
                        st = plates[sq]; st["inflight"] = False
                        if r is not None and r[1] > st["conf"]:
                            st["ids"], st["conf"], st["rt"] = r[0], r[1], time.time()
                            if r[1] >= a.plate_show_conf:
                                plate_ok.add(sq); n_read = len(plate_ok)
                if e is not None:
                    e["need"] -= 1; e["tm"].update(t)
                    e["det" if kind == "det" else "face"] = r
            except pyqueue.Empty:
                if any(not w.is_alive() for w in workers):
                    raise SystemExit("a worker died")
            while nxt in pending and pending[nxt]["need"] == 0:   # publish strictly in order (tracker needs it)
                e = pending.pop(nxt); nxt += 1
                frame, t_cap, det, faces, tm = e["frame"], e["t_cap"], e["det"] or [], e["face"], e["tm"]
                pt = trk_p.update([(d[1], tuple(d[2:]), "person") for d in det if d[0] == PERSON], t_cap)
                vt = trk_v.update([(d[1], tuple(d[2:]), VEHICLE[d[0]]) for d in det if d[0] in VEHICLE], t_cap)
                if plate_on:
                    now_t = time.time()
                    mf = rdm.nearest(t_cap)
                    for tid, b, ok, lab in vt:
                        if lab == "bicycle" or mf is None:
                            continue
                        st = plates.setdefault(tid, {"att": 0, "t": 0.0, "inflight": False, "ids": None, "conf": 0.0, "label": lab, "rt": 0.0})
                        if st["inflight"] and now_t - st["t"] > 5:
                            st["inflight"] = False                     # lost job
                        if st["inflight"] or st["att"] >= a.plate_attempts or st["conf"] >= a.plate_done_conf:
                            continue
                        if b[3] - b[1] < a.plate_min_px or now_t - st["t"] < a.plate_retry_s:
                            continue
                        fx, fy = mf[1].shape[1] / frame.shape[1], mf[1].shape[0] / frame.shape[0]
                        mx, my = (b[2] - b[0]) * 0.10, (b[3] - b[1]) * 0.10
                        x1, y1 = max(int((b[0] - mx) * fx), 0), max(int((b[1] - my) * fy), 0)
                        x2, y2 = min(int((b[2] + mx) * fx), mf[1].shape[1]), min(int((b[3] + my) * fy), mf[1].shape[0])
                        if x2 - x1 < 32 or y2 - y1 < 32:
                            continue
                        try:
                            plate_q.put_nowait((tid, np.ascontiguousarray(mf[1][y1:y2, x1:x2])))
                        except pyqueue.Full:
                            continue
                        st["att"] += 1; st["t"] = now_t; st["inflight"] = True
                    if (nxt - 1) % 100 == 0:                         # forget plates of tracks that are gone
                        alive = {tr["id"] for tr in trk_v.t}
                        for k in [k for k in plates if k not in alive]:
                            del plates[k]
                t_done = time.time()
                lat.append((t_done - t_cap) * 1000); lat = lat[-50:]
                fps_hist.append(t_done); fps_hist = [x for x in fps_hist if t_done - x < 3]
                fps = (len(fps_hist) - 1) / max(fps_hist[-1] - fps_hist[0], 1e-6) if len(fps_hist) > 1 else 0.0
                hud = [f"{fps:4.1f} fps | e2e {np.median(lat):.0f} ms | enc {tm.get('encoder_ms', 0):.0f} dec {tm.get('decoder_ms', 0):.0f} face {tm.get('face_ms', 0):.0f} ms | {len(dcards)} det card(s)",
                       f"people {len(pt)} ({trk_p.unique} tracks)" + (f" in {trk_p.n_in} out {trk_p.n_out}" if line else "") + f" | vehicles {len(vt)} ({trk_v.unique} tracks)"
                       + (f" in {trk_v.n_in} out {trk_v.n_out}" if line else "") + f" | faces {len(faces)}" + (f" | plates ok {n_read}" if plate_on else "")]
                im = draw(frame, [(i, b, ok, lab) for i, b, ok, lab in pt],
                          [(i, b, ok, lab, (f"{plate_text(plates[i]['ids'])} {plates[i]['conf']:.2f}" if plates.get(i) and plates[i]["ids"] and plates[i]["conf"] >= a.plate_show_conf else None)) for i, b, ok, lab in vt],
                          faces, hud, trk_p.line)
                buf = BytesIO(); im.save(buf, "JPEG", quality=80); jpg = buf.getvalue()
                hub.publish(jpg, {"fps": round(fps, 2), "e2e_ms_p50": round(float(np.median(lat)), 1), "people_now": len(pt), "people_tracks": trk_p.unique, "line_in": trk_p.n_in, "line_out": trk_p.n_out,
                                  "vehicles_now": len(vt), "vehicle_tracks": trk_v.unique, "vehicle_in": trk_v.n_in, "vehicle_out": trk_v.n_out, "plates_read": n_read,
                                  "recent_plates": [{"id": k, "label": v["label"], "text": plate_text(v["ids"]), "conf": v["conf"]}
                                                    for k, v in sorted(plates.items(), key=lambda kv: -kv[1]["rt"])[:10] if v["ids"] and v["conf"] >= a.plate_show_conf],
                                  "people_life": trk_p.life_stats(), "vehicle_life": trk_v.life_stats(),
                                  "faces_now": len(faces), "det_cards": len(dcards), **{k: round(v, 1) for k, v in {**tm, **tm_aux}.items()}})
                if (nxt - 1) % 50 == 0:
                    print(hud[0], "|", hud[1], "| life", trk_p.life_stats(), trk_v.life_stats(), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        for r_ in (rd, rdm):
            if r_ is not None:
                r_.stop = True
                if r_.proc:
                    r_.proc.kill()
        for q in (*det_qs, face_q, plate_q, ocr_q):
            try:
                q.put_nowait(None)
            except Exception:  # noqa: BLE001
                pass
        if a.save_jpg and jpg:
            Path(a.save_jpg).write_bytes(jpg)
        srv.shutdown()


if __name__ == "__main__":
    main()
