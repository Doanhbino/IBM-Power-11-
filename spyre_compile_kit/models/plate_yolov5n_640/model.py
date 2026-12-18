#!/usr/bin/env python3
"""Kit model `plate_yolov5n_640`: YOLOv5 from graph.json + weights_fp16.pt (yolov5_torch.py)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from yolov5_torch import load_graph  # noqa: E402

MODEL_SLUG = 'plate_yolov5n_640'
INPUT_SPECS = [{'name': 'images', 'arg': 'x', 'shape': [1, 3, 640, 640], 'dtype': 'float16'}]


def load_model(weights_path=None, device='cpu'):
    return load_graph(Path(__file__).resolve().parent, device=device, weights_path=weights_path)
