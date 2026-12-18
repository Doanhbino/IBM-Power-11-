"""Hand-written CPU decoder for plate_reg_v5 (Attention OCR), equivalent to the plate_ocr_v5_dec ONNX graph.

Same weights (read from the kit model's graph.json + weights_fp16.pt, fp32 on CPU), same 13 greedy decoding steps, but laid
out for the CPU: features stay [B,484,288] (no per-step NCHW<->NHWC copies), the attention score is a matvec
(tanh(P+q) @ v) instead of Mul + Transpose + ReduceSum, and the context is one bmm.
forward(feat [B,484,1,288]) -> (classes [B,13] int64, scores [B,13], softmax_tensor [B,13,33]) like the ONNX outputs."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

STEPS = 13


class FastPlateDecoder(nn.Module):
    def __init__(self, model_dir, weights_path=None, tanh_impl="native"):
        super().__init__()
        # "native" torch.tanh; "exp": tanh = 1-2/(exp(2x)+1); "exp2": same, but folded into the matvec (sum v*tanh = sum v
        # - 2 * (1/(exp(2x)+1)) @ v) with the factor 2 absorbed into the projected features / query: 3 passes, not 6.
        # Measured on Power11: native tanh 7.3 ns/elem vs exp 2.4 ns/elem (torch tanh is not vectorised on ppc64le).
        self.tanh_impl = tanh_impl
        assert tanh_impl in ("native", "exp", "exp2")
        model_dir = Path(model_dir)
        g = json.loads((model_dir / "graph.json").read_text(encoding="utf-8"))
        N, consts = g["nodes"], g["consts"]
        state = torch.load(str(weights_path or model_dir / "weights_fp16.pt"), map_location="cpu", weights_only=True)
        buf_of = {}
        for i, name in enumerate(g["weights"]):
            import re
            buf_of[name] = f"w{i}_" + re.sub(r"\W", "_", name)[-48:]

        def W(name):
            return state[buf_of[name]].float()

        # nodes by position in the (verified periodic) graph: step 0 = 0..36, then 35-node steps starting at 37
        assert N[1]["op"] == "Conv" and N[35]["op"] == "Gemm" and N[47]["op"] == "Gemm" and N[444]["op"] == "Gather"
        self.register_buffer("Wc", W(N[1]["in"][1]).reshape(288, 288).contiguous())            # [co,ci]
        self.register_buffer("q0", W(N[2]["in"][1]).reshape(1, 288))
        self.register_buffer("v", W(N[39]["in"][1]).reshape(288))
        self.register_buffer("Wq", W(N[35]["in"][1])); self.register_buffer("bq", W(N[35]["in"][2]))
        self.register_buffer("W1", W(N[47]["in"][1])); self.register_buffer("b1", W(N[47]["in"][2]))
        self.register_buffer("W2", W(N[48]["in"][1])); self.register_buffer("b2", W(N[48]["in"][2]))
        self.register_buffer("W3", W(N[53]["in"][1])); self.register_buffer("b3", W(N[53]["in"][2]))
        self.register_buffer("W4", W(N[55]["in"][1])); self.register_buffer("b4", W(N[55]["in"][2]))
        self.register_buffer("Wmap", W(N[439]["in"][1]))
        self.register_buffer("table", torch.tensor(consts[N[444]["in"][0]], dtype=torch.int64))
        self.register_buffer("h0", W(N[11]["in"][0]).reshape(1, 256))
        self.register_buffer("c0", W(N[24]["in"][1]).reshape(1, 256))
        # the step-0 nodes must use the same shared weights as the periodic steps (checked, not assumed)
        for a, b in ((12, 47), (13, 48), (18, 53), (20, 55)):
            assert N[a]["in"][1] == N[b]["in"][1] and N[a]["in"][2] == N[b]["in"][2], (a, b)
        assert torch.equal(self.h0, W(N[19]["in"][1]).reshape(1, 256)), "h0 differs between uses"

    def forward(self, feat):
        B = feat.shape[0]
        E = feat.reshape(B, 484, 288)
        k = 2.0 if self.tanh_impl == "exp2" else 1.0           # exp2 works on 2*(P+q)
        P = E @ (self.Wc * k).t()                             # 1x1 conv as a matmul: [B,484,288]
        h, c = self.h0.expand(B, 256), self.c0.expand(B, 256)
        q = self.q0.expand(B, 288) * k
        vsum = self.v.sum()
        buf = torch.empty_like(P)
        logits = []
        for t in range(STEPS):
            if t:
                q = (torch.cat([c, h], 1) @ self.Wq + self.bq) * k
            torch.add(P, q.unsqueeze(1), out=buf)
            if self.tanh_impl == "exp2":
                buf.exp_().add_(1.0).reciprocal_()
                score = vsum - 2.0 * (buf @ self.v)
            else:
                if self.tanh_impl == "exp":
                    buf.mul_(2.0).exp_().add_(1.0).reciprocal_().mul_(-2.0).add_(1.0)
                else:
                    torch.tanh(buf, out=buf)
                score = buf @ self.v
            w = F.softmax(score, dim=-1)                       # [B,484]
            ctx = torch.bmm(w.unsqueeze(1), E).squeeze(1)      # [B,288]
            lg = (torch.cat([h, ctx], 1) @ self.W1 + self.b1) @ self.W2 + self.b2
            logits.append(lg)
            if t == STEPS - 1:
                break
            oh = F.one_hot(lg.argmax(1), 40).to(lg.dtype)
            u = torch.cat([oh, ctx], 1) @ self.W3 + self.b3
            gates = torch.cat([u, h], 1) @ self.W4 + self.b4
            gi, gg, gf, go = gates.split(256, 1)
            c = (torch.sigmoid(gf + 1.0) * c + torch.sigmoid(gi) * torch.tanh(gg)).clamp(-10.0, 10.0)
            h = torch.sigmoid(go) * torch.tanh(c)
        sm = F.softmax(torch.stack(logits, 1), dim=-1)         # [B,13,40]
        scores = sm.amax(-1)
        soft = (sm @ self.Wmap).clamp(0.0, 1.0)
        classes = self.table[sm.argmax(-1)]
        return classes, scores, soft


def load_fast_decoder(kit_dir, tanh_impl=None):
    import os
    tanh_impl = tanh_impl or os.environ.get("PLATE_DEC_TANH", "exp2")   # native | exp | exp2
    mdir = Path(kit_dir) / "models" / "plate_ocr_v5_dec"
    return FastPlateDecoder(mdir, mdir / "weights_fp16.pt", tanh_impl=tanh_impl).eval()
