#!/usr/bin/env python3
"""Kit model `plate_ocr_v5_core`: ONNX graph replayed by onnx_torch.OnnxGraphModule (graph.json + weights_fp16.pt)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from onnx_torch import load_graph  # noqa: E402

MODEL_SLUG = 'plate_ocr_v5_core'
INPUT_SPECS = [{'name': 'AttentionOcr_v1/conv_tower_fn/INCE/InceptionV3/Conv2d_1a_3x3/Conv2D__76:0', 'arg': 'x0', 'shape': [1, 3, 200, 200], 'dtype': 'float16'}]


def load_model(weights_path=None, device='cpu'):
    return load_graph(Path(__file__).resolve().parent, device=device, weights_path=weights_path)
