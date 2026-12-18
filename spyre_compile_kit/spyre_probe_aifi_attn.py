#!/usr/bin/env python3
"""Probe formulations of the RT-DETR AIFI self-attention (8 heads, 400 tokens, d=32) on Spyre.
Inputs q [1,8,400,32], kT [1,8,32,400], v [1,8,400,32] from a CPU reference run; each formulation is compiled in a child process
and compared (softmax P and output) against CPU FP32. Run in the container:  python3 spyre_probe_aifi_attn.py [--only A B]"""
from __future__ import annotations
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
import torch
import torch.nn as nn
import torch.nn.functional as F

H, T, D = 8, 400, 32


def softmax_manual(s):
    m = s.amax(dim=-1, keepdim=True)
    e = torch.exp(s - m)
    return e / e.sum(dim=-1, keepdim=True)


class Form(nn.Module):
    def __init__(self, name):
        super().__init__(); self.name = name

    def forward(self, q, kT, v):
        n = self.name
        if n == "A_current":
            s = torch.stack([q[0, h].contiguous() @ kT[0, h].contiguous() for h in range(H)], 0).unsqueeze(0)
            p = F.softmax(s, dim=-1)
            o = torch.stack([p[0, h].contiguous() @ v[0, h].contiguous() for h in range(H)], 0).unsqueeze(0)
        elif n == "B_yolo_style":   # q^T per head, softmax 4D, out^T = V^T @ P^T (as yolo11m_ph_full)
            qT = q.permute(0, 1, 3, 2).contiguous()                       # [1,H,D,T]
            vT = v.permute(0, 1, 3, 2).contiguous()                       # [1,H,D,T]
            s = torch.stack([qT.reshape(H, D, T)[h].t().contiguous() @ kT.reshape(H, D, T)[h] for h in range(H)], 0).reshape(1, H, T, T)
            p = F.softmax(s, dim=-1)
            pt = p.permute(0, 1, 3, 2)
            oT = torch.stack([vT.reshape(H, D, T)[h] @ pt.reshape(H, T, T)[h] for h in range(H)], 0).reshape(1, H, D, T)
            o = oT.permute(0, 1, 3, 2)
        elif n == "C_softmax2d":
            s = [q[0, h].contiguous() @ kT[0, h].contiguous() for h in range(H)]
            p = torch.stack([F.softmax(x, dim=-1) for x in s], 0).unsqueeze(0)
            o = torch.stack([p[0, h].contiguous() @ v[0, h].contiguous() for h in range(H)], 0).unsqueeze(0)
        elif n == "D_manual_softmax":
            s = torch.stack([q[0, h].contiguous() @ kT[0, h].contiguous() for h in range(H)], 0).unsqueeze(0)
            p = softmax_manual(s)
            o = torch.stack([p[0, h].contiguous() @ v[0, h].contiguous() for h in range(H)], 0).unsqueeze(0)
        elif n == "E_yolo_scores_cur_av":
            qT = q.permute(0, 1, 3, 2).contiguous()
            s = torch.stack([qT.reshape(H, D, T)[h].t().contiguous() @ kT.reshape(H, D, T)[h] for h in range(H)], 0).reshape(1, H, T, T)
            p = F.softmax(s, dim=-1)
            o = torch.stack([p[0, h].contiguous() @ v[0, h].contiguous() for h in range(H)], 0).unsqueeze(0)
        elif n == "F_cur_scores_yolo_av":
            s = torch.stack([q[0, h].contiguous() @ kT[0, h].contiguous() for h in range(H)], 0).unsqueeze(0)
            p = F.softmax(s, dim=-1)
            vT = v.permute(0, 1, 3, 2).contiguous(); pt = p.permute(0, 1, 3, 2)
            oT = torch.stack([vT.reshape(H, D, T)[h] @ pt.reshape(H, T, T)[h] for h in range(H)], 0).reshape(1, H, D, T)
            o = oT.permute(0, 1, 3, 2)
        elif n == "G_manual_yolo_av":
            qT = q.permute(0, 1, 3, 2).contiguous(); vT = v.permute(0, 1, 3, 2).contiguous()
            s = torch.stack([qT.reshape(H, D, T)[h].t().contiguous() @ kT.reshape(H, D, T)[h] for h in range(H)], 0).reshape(1, H, T, T)
            p = softmax_manual(s)
            pt = p.permute(0, 1, 3, 2)
            oT = torch.stack([vT.reshape(H, D, T)[h] @ pt.reshape(H, T, T)[h] for h in range(H)], 0).reshape(1, H, D, T)
            o = oT.permute(0, 1, 3, 2)
        elif n == "H_scores_only":
            p = torch.stack([q[0, h].contiguous() @ kT[0, h].contiguous() for h in range(H)], 0).unsqueeze(0)
            o = p[..., :D]
        else:
            raise SystemExit(n)
        return p, o


NAMES = ["A_current", "B_yolo_style", "C_softmax2d", "D_manual_softmax", "E_yolo_scores_cur_av", "F_cur_scores_yolo_av", "G_manual_yolo_av", "H_scores_only"]


def inputs():
    sys.path.insert(0, str(HERE))
    import numpy as np, onnx_torch
    md = HERE / "models" / "rtdetrv2_r18_enc3"
    m = onnx_torch.load_graph(md, "cpu", md / "weights_fp16.pt").float().eval()
    n73, n75 = m.nodes[73], m.nodes[75]
    m.output_names = [n73["in"][0], n73["in"][1], n75["in"][1]]
    x = torch.from_numpy(np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32))
    with torch.no_grad():
        return [t.float().contiguous() for t in m(x)]


def child(name):
    import numpy as np
    torch.set_num_threads(8)
    import torch_sendnn  # noqa: F401
    q, kT, v = inputs()
    with torch.no_grad():
        s = q @ kT; pr = torch.softmax(s, -1); orf = pr @ v
        if name == "H_scores_only":
            pr, orf = s, s[..., :D]
        comp = torch.compile(Form(name).eval(), backend="sendnn", dynamic=False)
        p, o = comp(q.half().contiguous(), kT.half().contiguous(), v.half().contiguous())
    p, o = p.detach().cpu().float(), o.detach().cpu().float()
    cs = lambda a, b: round(float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0)), 5)
    print("RESULT " + json.dumps({"P_cos": cs(p, pr), "P_maxabs": round(float((p - pr).abs().max()), 4), "out_cos": cs(o, orf), "out_maxabs": round(float((o - orf).abs().max()), 4), "out_absmax": round(float(orf.abs().max()), 3)}))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--child"); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.child:
        return child(a.child)
    for n in (a.only or NAMES):
        p = subprocess.run([sys.executable, str(HERE / "spyre_probe_aifi_attn.py"), "--child", n], cwd=tempfile.mkdtemp(prefix="aifi_"), capture_output=True, text=True)
        out = p.stdout + p.stderr
        res = [l for l in out.splitlines() if l.startswith("RESULT ")]
        dt = [l.strip() for l in out.splitlines() if "DtException:" in l][:1]
        print(n, res[0][7:] if p.returncode == 0 and res else f"FAIL {dt}", flush=True)


if __name__ == "__main__":
    main()
