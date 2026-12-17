#!/usr/bin/env python3
"""Kit model `plate_ocr_v5_dec`: ONNX graph replayed by onnx_torch.OnnxGraphModule (graph.json + weights_fp16.pt)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from onnx_torch import load_graph  # noqa: E402

MODEL_SLUG = 'plate_ocr_v5_dec'
INPUT_SPECS = [{'name': 'AttentionOcr_v1/sequence_logit_fn/SQLR/LSTM/attention_decoder/Reshape:0', 'arg': 'x0', 'shape': [1, 484, 1, 288], 'dtype': 'float16'}, {'name': 'AttentionOcr_v1/sequence_logit_fn/SQLR/LSTM/attention_decoder/Conv2D:0', 'arg': 'x1', 'shape': [1, 288, 484, 1], 'dtype': 'float16'}]


def load_model(weights_path=None, device='cpu'):
    return load_graph(Path(__file__).resolve().parent, device=device, weights_path=weights_path)
