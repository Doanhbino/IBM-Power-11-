#!/usr/bin/env python3
"""Kit model `rtdetrv2_r18_enc3`: ONNX graph replayed by onnx_torch.OnnxGraphModule (graph.json + weights_fp16.pt)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from onnx_torch import load_graph  # noqa: E402

MODEL_SLUG = 'rtdetrv2_r18_enc3'
INPUT_SPECS = [{'name': 'images', 'arg': 'x0', 'shape': [1, 3, 640, 640], 'dtype': 'float16'}]


def load_model(weights_path=None, device='cpu'):
    return load_graph(Path(__file__).resolve().parent, device=device, weights_path=weights_path)
