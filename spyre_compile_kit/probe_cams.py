#!/usr/bin/env python3
"""Probe real RTSP cameras: reachable? codec, resolution, declared fps, and the fps/CPU actually measured while decoding for a few seconds.
Reads one RTSP URL per line from a text file (keep that file out of git: it holds passwords). Passwords are never printed; cameras are shown as
'cam N host:port'. Run on the server:   python3 probe_cams.py cams.txt --ffmpeg /opt/ffenv/bin/ffmpeg --ffmpeg-libs /opt/ffenv/lib"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_server import load_rtsp_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file"); ap.add_argument("--ffmpeg", default="ffmpeg"); ap.add_argument("--ffmpeg-libs", default=None)
    ap.add_argument("--seconds", type=float, default=8.0, help="decode time per camera")
    a = ap.parse_args()
    env = dict(os.environ)
    if a.ffmpeg_libs:
        env["LD_LIBRARY_PATH"] = a.ffmpeg_libs + ":" + env.get("LD_LIBRARY_PATH", "")
    ffprobe = a.ffmpeg.replace("ffmpeg", "ffprobe")
    rows = []
    for i, url in enumerate(load_rtsp_file(a.file)):
        u = urlsplit(url); name = f"cam {i + 1} {u.hostname}:{u.port or 554}"
        row = {"cam": name}
        r = subprocess.run([ffprobe, "-v", "error", "-rtsp_transport", "tcp", "-timeout", "10000000", "-select_streams", "v:0", "-show_entries",
                            "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,bit_rate", "-of", "json", url],
                           capture_output=True, text=True, env=env, timeout=40)
        try:
            st = json.loads(r.stdout)["streams"][0]
            row.update(codec=st.get("codec_name"), size=f"{st.get('width')}x{st.get('height')}", declared_fps=st.get("avg_frame_rate"))
        except Exception:  # noqa: BLE001
            err = (r.stderr or "no output").strip().splitlines()[-1:] or [""]
            row["error"] = re.sub(r"rtsp://\S+", "rtsp://***", err[0])[:160]; rows.append(row); print(row, flush=True); continue
        t0 = time.time(); c0 = os.times()
        d = subprocess.run([a.ffmpeg, "-v", "error", "-nostdin", "-rtsp_transport", "tcp", "-timeout", "10000000", "-t", str(a.seconds), "-i", url,
                            "-an", "-f", "null", "-", "-stats"], capture_output=True, text=True, env=env, timeout=a.seconds + 40)
        wall = time.time() - t0; c1 = os.times()
        fr = re.findall(r"frame=\s*(\d+)", d.stderr)
        n = int(fr[-1]) if fr else 0
        row.update(measured_fps=round(n / wall, 1) if wall else 0, decode_cpu_s_per_s=round(((c1.children_user - c0.children_user) + (c1.children_system - c0.children_system)) / wall, 2))
        rows.append(row); print(row, flush=True)
    print("\nOK:", sum("error" not in r for r in rows), "/", len(rows), "cameras")


if __name__ == "__main__":
    main()
