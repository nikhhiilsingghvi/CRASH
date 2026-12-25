import torch
import time
import numpy as np
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.train_fusion import CrashPredictionSystem

def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = CrashPredictionSystem(freeze_backbone=True, pretrained_backbone=False).to(device)
    
    ckpt_path = ROOT / "checkpoints" / "fusion" / "best.pt"
    if not ckpt_path.exists():
        sys.exit(f"No checkpoint at {ckpt_path}. Train with scripts/train_fusion.py first.")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    
    # Dummy data
    vis = torch.randn(1, 40, 3, 224, 224).to(device)
    graph = torch.randn(1, 10, 6, 16).to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            model(vis, graph, mc_samples=1)
            
    sync = torch.cuda.synchronize if device.type == 'cuda' else (lambda: None)
    latencies = []
    with torch.no_grad():
        for _ in range(50):
            sync()
            t0 = time.perf_counter()
            model(vis, graph, mc_samples=1) # Single pass for latency measurement
            sync()
            latencies.append((time.perf_counter() - t0) * 1000)
            
    print(f"Device      : {device}  (input: 1 x 40 frames, 6 vehicles)")
    print(f"Mean Latency: {np.mean(latencies):.2f} ms")
    print(f"95th Pctl   : {np.percentile(latencies, 95):.2f} ms")

if __name__ == '__main__':
    main()
