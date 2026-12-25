"""
Build a TensorRT FP16 engine from the exported ONNX model (Jetson / NVIDIA GPU)
==============================================================================
Needs TensorRT, which only installs on NVIDIA hardware. It builds the engine
file; timing the engine and INT8 calibration are not written yet (see the
roadmap in README.md). Not tested in this repo's CI, which has no GPU.

Usage:
  python scripts/export_onnx.py --ckpt checkpoints/fusion/best.pt
  python scripts/benchmark_trt.py --onnx checkpoints/fusion/model.onnx
"""

import sys
import time
import argparse
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:
    import tensorrt as trt
except ImportError:
    trt = None

def build_engine(onnx_file_path, engine_file_path, fp16=True):
    """Build a TensorRT Engine from an ONNX graph."""
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30) # 1GB
    
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("Enabled FP16 Precision")

    # Parse ONNX
    with open(onnx_file_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('ERROR: Failed to parse the ONNX file.')
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None

    # export_onnx.py writes fixed input shapes, so no optimisation profile is needed

    print(f"Building TensorRT Engine... (This may take a few minutes)")
    engine = builder.build_serialized_network(network, config)
    
    if engine is None:
        print("Failed to build engine")
        return None
        
    with open(engine_file_path, "wb") as f:
        f.write(engine)
        
    print(f"Successfully saved engine to {engine_file_path}")
    return engine


def main():
    parser = argparse.ArgumentParser(description="TensorRT Benchmark")
    parser.add_argument("--onnx", type=str, default="checkpoints/fusion/model.onnx")
    parser.add_argument("--engine", type=str, default="checkpoints/fusion/model.engine")
    args = parser.parse_args()

    if trt is None:
        sys.exit("TensorRT is not installed. It needs an NVIDIA GPU or Jetson: "
                 "pip install tensorrt --extra-index-url https://pypi.nvidia.com")

    onnx_path = ROOT / args.onnx
    engine_path = ROOT / args.engine
    
    if not onnx_path.exists():
        sys.exit(f"ONNX model not found at {onnx_path}. Run scripts/export_onnx.py first.")
        
    if not engine_path.exists():
        if build_engine(str(onnx_path), str(engine_path), fp16=True) is None:
            sys.exit(1)
    else:
        print(f"Found existing engine at {engine_path}")
        

if __name__ == "__main__":
    main()
