#!/usr/bin/env python3
"""Measure CPU cost of video decode (+ resize) per camera on the Power host (GĐ2 of the PoC plan).

Uses ffmpeg/ffprobe only (no OpenCV). For each variant it runs N concurrent ffmpeg processes that decode the
same file as fast as possible and reports the CPU-seconds each one burned per second of video:

    cores_per_camera = total_cpu_s / (N * video_duration_s)      # CPU needed to decode ONE real-time stream

Variants (`--variants`):
  full        decode every frame, discard                          (baseline: AI sees every frame)
  noref       -skip_frame noref: skip non-reference frames          (O2: fewer frames, much cheaper)
  key         -skip_frame nokey: key frames only                    (lower bound)
  scale       decode every frame + swscale to --scale-w x auto      (cost of resize in ffmpeg)
  noref_scale noref + swscale
  rgb_pipe    decode + scale + rgb24 rawvideo through a pipe        (what a Python worker would read)

Also times the Python-side per-frame preprocessing (numpy letterbox, PIL resize, fp16 cast) on one
full-resolution frame, so decode and preprocess can be compared in the same unit.

Examples:
  python3 scripts/bench_decode.py --gen h265:2560x1440:20 --procs 1 8 --out results_run/bench_decode.json
  python3 scripts/bench_decode.py --video cam1.mp4 --procs 1 4 16 --threads 1
Notes: synthetic clips (--gen) are only a rough proxy; use real camera footage for the real answer.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def probe(path: str) -> dict:
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,width,height,avg_frame_rate,nb_frames,duration,profile,pix_fmt",
             "-show_entries", "format=duration", "-of", "json", path])
    if r.returncode:
        raise SystemExit(f"ffprobe failed: {r.stderr.strip()}")
    j = json.loads(r.stdout)
    s = j["streams"][0]
    num, den = (s.get("avg_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    dur = float(s.get("duration") or j["format"].get("duration") or 0)
    nb = int(s["nb_frames"]) if str(s.get("nb_frames", "")).isdigit() else int(round(dur * fps))
    return {"codec": s["codec_name"], "profile": s.get("profile"), "width": s["width"], "height": s["height"],
            "pix_fmt": s.get("pix_fmt"), "fps": round(fps, 3), "duration_s": dur, "frames": nb}


def gen_clip(spec: str, out: Path) -> None:
    """spec = codec:WxH:seconds[:fps]  codec in h264|h265. Synthetic moving content (testsrc2 + noise)."""
    parts = spec.split(":")
    codec, size, secs = parts[0], parts[1], parts[2]
    fps = parts[3] if len(parts) > 3 else "25"
    enc = {"h264": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26"],
           "h265": ["-c:v", "libx265", "-preset", "veryfast", "-crf", "28", "-x265-params", "log-level=error"]}[codec]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}:duration={secs}",
           "-vf", "noise=alls=12:allf=t", "-pix_fmt", "yuv420p", "-g", str(int(fps) * 2), *enc, str(out)]
    print("generating:", " ".join(cmd), flush=True)
    r = run(cmd)
    if r.returncode:
        raise SystemExit(r.stderr)


def variant_args(name: str, a) -> tuple[list[str], list[str], bool]:
    """-> (input options, output options, use_pipe)."""
    th = ["-threads", str(a.threads)]
    skip = {"noref": ["-skip_frame", "noref"], "noref_scale": ["-skip_frame", "noref"], "key": ["-skip_frame", "nokey"]}
    scale = ["-vf", f"scale={a.scale_w}:-2"]
    if name == "full":
        return th, ["-an", "-f", "null", "-"], False
    if name in ("noref", "key"):
        return th + skip[name], ["-an", "-vsync", "0", "-f", "null", "-"], False
    if name == "scale":
        return th, [*scale, "-an", "-f", "null", "-"], False
    if name == "noref_scale":
        return th + skip[name], [*scale, "-an", "-vsync", "0", "-f", "null", "-"], False
    if name == "rgb_pipe":
        return th, ["-vf", f"scale={a.scale_w}:-2,format=rgb24", "-an", "-f", "rawvideo", "pipe:1"], True
    raise SystemExit(f"unknown variant {name}")


def run_parallel(video: str, name: str, nproc: int, a) -> dict:
    inopts, outopts, use_pipe = variant_args(name, a)
    procs, t0 = [], time.perf_counter()
    for _ in range(nproc):
        cmd = ["ffmpeg", "-v", "error", "-nostdin", *inopts, "-i", video, *outopts]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE if use_pipe else subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    # drain pipes (rgb_pipe) so ffmpeg is not blocked; count bytes to derive frames kept
    nbytes = [0] * nproc
    if use_pipe:
        import selectors
        sel = selectors.DefaultSelector()
        for i, p in enumerate(procs):
            sel.register(p.stdout, selectors.EVENT_READ, i)
        open_n = nproc
        while open_n:
            for key, _ in sel.select():
                chunk = os.read(key.fileobj.fileno(), 1 << 20)
                if chunk:
                    nbytes[key.data] += len(chunk)
                else:
                    sel.unregister(key.fileobj); open_n -= 1
    cpu, ok = [], 0
    for p in procs:
        _, status, ru = os.wait4(p.pid, 0)
        p.returncode = 0  # reaped manually
        cpu.append(ru.ru_utime + ru.ru_stime)
        ok += int(os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0)
    wall = time.perf_counter() - t0
    return {"cpu_s": cpu, "wall_s": wall, "ok": ok, "bytes": nbytes}


def frames_out(video: str, name: str, a) -> int | None:
    """Frames actually passed on by this variant (ffmpeg -stats are noisy; count via ffprobe packets of the filtered decode)."""
    inopts, _, _ = variant_args(name, a)
    skip = [x for i, x in enumerate(inopts) if x == "-skip_frame"]
    if not skip:
        return None
    mode = inopts[inopts.index("-skip_frame") + 1]
    r = run(["ffprobe", "-v", "error", "-skip_frame", mode, "-select_streams", "v:0", "-show_entries", "frame=pict_type",
             "-of", "csv=p=0", video])
    return len([l for l in r.stdout.splitlines() if l.strip()]) if r.returncode == 0 else None


def preprocess_bench(video: str, info: dict, a) -> dict:
    """Time per-frame Python preprocessing on one full-resolution RGB frame."""
    w, h = info["width"], info["height"]
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", video, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                       capture_output=True)
    if r.returncode or len(r.stdout) < w * h * 3:
        return {"error": "could not extract a frame"}
    img = np.frombuffer(r.stdout[: w * h * 3], np.uint8).reshape(h, w, 3).copy()
    out: dict = {"frame": f"{w}x{h}"}

    def timeit(fn, n=15):
        fn()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1000)
        return {"p50_ms": round(statistics.median(ts), 2), "min_ms": round(min(ts), 2)}

    sys.path.insert(0, str(HERE.parent / "spyre_compile_kit"))
    try:
        from spyre_run_yolo11m_cut import letterbox
        out["numpy_letterbox_640"] = timeit(lambda: letterbox(img, 640), 5)
    except Exception as e:  # noqa: BLE001
        out["numpy_letterbox_640"] = {"error": str(e)[:100]}
    try:
        from PIL import Image
        pil = Image.fromarray(img)
        def pil_lb():
            r = min(640 / h, 640 / w)
            im = pil.resize((int(round(w * r)), int(round(h * r))), Image.BILINEAR)
            c = Image.new("RGB", (640, 640), (114, 114, 114)); c.paste(im, (0, (640 - im.height) // 2))
            return np.asarray(c)
        out["pil_resize_letterbox_640"] = timeit(pil_lb)
        small = pil_lb()
    except ImportError:
        small = np.zeros((640, 640, 3), np.uint8)
    f32 = (small.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    out["to_chw_float32"] = timeit(lambda: (small.astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy())
    try:
        import torch
        out["to_fp16_contiguous"] = timeit(lambda: torch.from_numpy(f32).half().contiguous())
    except ImportError:
        out["to_fp16_contiguous"] = {"note": "torch not installed here"}
    out["note"] = "single thread of numpy; PIL path is the cheaper one if present"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="video file (use real camera footage, 4MP H.265/H.264 for the PoC)")
    src.add_argument("--gen", help="synthetic clip: codec:WxH:seconds[:fps], e.g. h265:2560x1440:20")
    ap.add_argument("--variants", nargs="+", default=["full", "noref", "key", "scale", "noref_scale", "rgb_pipe"])
    ap.add_argument("--procs", type=int, nargs="+", default=[1, 8], help="concurrent decoders (= simulated cameras)")
    ap.add_argument("--threads", type=int, default=1, help="ffmpeg decoder threads per stream")
    ap.add_argument("--scale-w", type=int, default=640)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--no-preprocess", action="store_true")
    ap.add_argument("--out", default="results_run/bench_decode.json")
    a = ap.parse_args()

    tmp = None
    video = a.video
    if a.gen:
        tmp = tempfile.TemporaryDirectory(prefix="bench_decode_")
        video = str(Path(tmp.name) / "clip.mp4")
        gen_clip(a.gen, Path(video))
    info = probe(video)
    print("video:", json.dumps(info), flush=True)
    dur = info["duration_s"] or info["frames"] / max(info["fps"], 1)
    report: dict = {"video": video if a.video else f"synthetic {a.gen}", "info": info, "threads_per_stream": a.threads,
                    "logical_cpus": os.cpu_count(), "variants": {}}
    for v in a.variants:
        fo = frames_out(video, v, a)
        kept = fo if fo is not None else info["frames"]
        entry: dict = {"frames_kept": kept, "kept_fps_at_source": round(kept / dur, 2), "runs": {}}
        for n in a.procs:
            best = None
            for _ in range(a.repeat):
                r = run_parallel(video, v, n, a)
                if r["ok"] != n:
                    entry["runs"][str(n)] = {"error": f"{n - r['ok']} ffmpeg process(es) failed"}; best = None; break
                tot = sum(r["cpu_s"])
                cur = {"cores_per_camera_realtime": round(tot / (n * dur), 4),
                       "cpu_s_per_stream_mean": round(tot / n, 3),
                       "wall_s": round(r["wall_s"], 2),
                       "speed_x_realtime_per_stream": round(dur / r["wall_s"], 2),
                       "realtime_ok": bool(dur / r["wall_s"] >= 1.0)}
                if v == "rgb_pipe":
                    cur["frames_read_per_stream"] = int(r["bytes"][0] // (a.scale_w * (int(info["height"] * a.scale_w / info["width"]) // 2 * 2) * 3))
                if best is None or cur["cores_per_camera_realtime"] < best["cores_per_camera_realtime"]:
                    best = cur
            if best:
                entry["runs"][str(n)] = best
                print(f"{v:12s} N={n:3d}: {best['cores_per_camera_realtime']:.4f} core/camera, "
                      f"{best['speed_x_realtime_per_stream']}x realtime/stream", flush=True)
        report["variants"][v] = entry
    if not a.no_preprocess:
        report["python_preprocess"] = preprocess_bench(video, info, a)
        print("preprocess:", json.dumps(report["python_preprocess"]), flush=True)
    report["note"] = ("cores_per_camera_realtime = CPU seconds per second of video for one stream (decode as fast as possible). "
                      "Multiply by cameras for the decode share of the 15 physical cores; check realtime_ok at high N "
                      "(if speed_x < 1 the host cannot decode that many streams at source rate).")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("saved", a.out)


if __name__ == "__main__":
    main()
