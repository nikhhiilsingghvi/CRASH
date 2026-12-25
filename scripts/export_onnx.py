"""
Export the CrashPredictionSystem fusion model to ONNX and check it
=================================================================
ONNX is the step before a TensorRT engine (scripts/benchmark_trt.py).

The model is traced, so the exported graph has fixed shapes: one clip of
--frames frames and --vehicles vehicles. Python loops and branches in the
model (the per-sample graph loop, window padding) are frozen at those
shapes, so export with the shapes you will run at.

After export, the script runs the same random input through PyTorch and
ONNX Runtime and fails if the crash probabilities differ by more than
--tolerance.

Usage:
  python scripts/export_onnx.py --ckpt checkpoints/fusion/best.pt
  python scripts/export_onnx.py --random-weights --output /tmp/model.onnx   # pipeline check, no training needed
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_fusion import CrashPredictionSystem

OUTPUT_NAMES = ['logits', 'probabilities', 'fusion_weights', 'mstt_logits', 'gnn_logits', 'gnn_risk']


class _ExportWrapper(torch.nn.Module):
    """ONNX needs a tuple of tensors, not a dict."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, visual_seq, graph_seq):
        out = self.model(visual_seq, graph_seq, mc_samples=1)
        return tuple(out[name] for name in OUTPUT_NAMES)


def export(model, output_path: Path, frames: int, vehicles: int, opset: int, tolerance: float):
    model.eval()
    wrapper = _ExportWrapper(model).eval()
    torch.manual_seed(0)
    dummy_vis = torch.randn(1, frames, 3, 224, 224)
    dummy_graph = torch.randn(1, 10, vehicles, 16)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Exporting with fixed shapes: 1 clip x {frames} frames, {vehicles} vehicles")
    torch.onnx.export(
        wrapper, (dummy_vis, dummy_graph), str(output_path),
        export_params=True, opset_version=opset, do_constant_folding=True,
        input_names=['visual_seq', 'graph_seq'], output_names=OUTPUT_NAMES,
    )
    print(f"Saved {output_path} ({output_path.stat().st_size / 2**20:.1f} MB)")

    import onnxruntime as ort
    session = ort.InferenceSession(str(output_path), providers=['CPUExecutionProvider'])
    onnx_probs = session.run(['probabilities'], {
        'visual_seq': dummy_vis.numpy(), 'graph_seq': dummy_graph.numpy()})[0]
    with torch.no_grad():
        torch_probs = wrapper(dummy_vis, dummy_graph)[1].numpy()
    diff = float(np.abs(onnx_probs - torch_probs).max())
    print(f"Max difference between PyTorch and ONNX Runtime probabilities: {diff:.2e}")
    if diff > tolerance:
        raise SystemExit(f"FAIL: difference is above the tolerance of {tolerance}")
    print("OK: ONNX output matches PyTorch")
    return diff


def main():
    parser = argparse.ArgumentParser(description="Export the fusion model to ONNX")
    parser.add_argument("--ckpt", type=str, default="checkpoints/fusion/best.pt")
    parser.add_argument("--random-weights", action="store_true",
                        help="export an untrained model, to test the export path")
    parser.add_argument("--output", type=str, default="checkpoints/fusion/model.onnx")
    parser.add_argument("--frames", type=int, default=30,
                        help="clip length; match cloud.temporal.sequence_length")
    parser.add_argument("--vehicles", type=int, default=6)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()

    model = CrashPredictionSystem(pretrained_backbone=False)
    if args.random_weights:
        print("Using random weights (export check only)")
    else:
        if not Path(args.ckpt).exists():
            sys.exit(f"Checkpoint not found at {args.ckpt}. Train it with scripts/train_fusion.py, "
                     "or pass --random-weights to test the export.")
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    # Export on CPU: tracing is device-independent and the check runs on CPU
    export(model.cpu(), Path(args.output), args.frames, args.vehicles, args.opset, args.tolerance)


if __name__ == "__main__":
    main()
