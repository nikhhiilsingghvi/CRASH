<div align="center">

# CRASH: Edge-AI Crash Detection and Early Warning

[![Smoke test](https://github.com/nikhhiilsingghvi/CRASH/actions/workflows/smoke.yml/badge.svg)](https://github.com/nikhhiilsingghvi/CRASH/actions/workflows/smoke.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5-red.svg)](https://pytorch.org/)

**Research prototype that watches traffic video and warns before vehicles collide.**

</div>

---

## The problem

Most crash systems react after impact. Traffic cameras already see the seconds before a crash: a car closing too fast, a sudden swerve. CRASH tries to turn that into a warning early enough for a traffic operator or an emergency service to act.

It has two layers:

1. **A rule that works today.** YOLOv8 finds road users, ByteTrack gives each one an ID across frames, and a time-to-collision (TTC) check warns when two tracks will touch within 5 seconds at their current velocities.
2. **A learned model in progress.** A multimodal network (ResNet18 + a multi-scale temporal transformer + a graph neural network over the vehicles, with Monte Carlo Dropout for uncertainty) predicts a crash probability from the last 30 frames.

## Status

| Part | State |
|------|-------|
| Detection + tracking (YOLOv8, ByteTrack) | Works, using the pretrained COCO model |
| Time-to-collision warning | Works, tested. Image-plane estimate (pixels/s), no camera calibration |
| Fusion model (MSTT-CA + ST-GNN + MC Dropout) | Code, training scripts and tests exist. No trained weights in the repo |
| FastAPI server, Prometheus metrics, React dashboard | Work, tested in CI |
| ONNX export | Works; CI checks the ONNX output matches PyTorch |
| TensorRT engine | Build script only; needs an NVIDIA GPU, not tested |
| Evaluation on real crash video | Evaluation script exists; **no results yet** |
| Docker / Kubernetes | Files exist; not tested on a cluster |

**No accuracy, warning-time or latency figures are claimed.** They will be added only once they can be reproduced from this repo on held-out, labelled video.

Without a fusion checkpoint in `checkpoints/fusion/best.pt`, the API and CLI run detection, tracking and TTC only, and `crash_probability` stays 0.

---

## Architecture

```
 Camera / RTSP / video file
            │
            ▼
   YOLOv8 detection ──► ByteTrack IDs ──► per-track velocity & acceleration   (inference/motion.py)
            │                                   │
            │                                   ▼
            │                       Time-to-collision check ──► "Collision in 1.2 s" alert
            │
            ▼  last 30 frames, 224×224
   ResNet18 features ──► MSTT-CA (8 / 16 / 32-frame causal transformers) ──┐
                                                                          ├─► fusion gate ──► MC Dropout ──► crash probability
   vehicle graph (pos, vel, accel, size, class) ──► ST-GNN (GAT + GRU) ───┘                                   + uncertainty
            │
            ▼
   Risk level (none / low / medium / high / critical) ──► alert ──► FastAPI ──► dashboard, Prometheus, Grafana
```

| Component | What it does | File |
|-----------|--------------|------|
| Motion + TTC | Velocity from ByteTrack IDs, smoothed; closest-approach time for every pair of tracks seen 3+ times | `inference/motion.py` |
| MSTT-CA | Three causal transformers over the last 8, 16 and 32 frames, mixed by a learned gate | `models/temporal/mstt_transformer.py` |
| ST-GNN | Graph attention over vehicles within a 30-unit radius, GRU over time, per-vehicle risk | `scripts/train_st_gnn.py` (`SimpleSTGNN`) |
| Fusion | Gates the video logits, graph logits and graph risk, then a small classifier; MC Dropout on that head | `scripts/train_fusion.py` (`CrashPredictionSystem`) |
| Pipeline | Ties it together frame by frame; risk levels and alerts | `inference/pipeline.py` |
| API | `/predict`, `/video_feed`, `/alerts`, `/metrics`, `/prometheus` | `api/server.py` |
| Dashboard | React + Vite, polls the API | `dashboard/` |

---

## Quick start

Needs Python 3.10 or 3.11. A GPU is optional for inference.

```bash
git clone https://github.com/nikhhiilsingghvi/CRASH.git
cd CRASH
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # without an NVIDIA GPU, install onnxruntime in place of onnxruntime-gpu
python -m pytest                  # 21 tests, under a minute on a laptop CPU
```

YOLOv8 weights (`yolov8s.pt`) download automatically on first run.

### Run on a video

```bash
python inference/pipeline.py --video path/to/traffic.mp4 --output results/
# add --no-display on a server or over SSH; use --rtsp rtsp://... for a live camera
```

It writes `results/<video name>_annotated.mp4` with boxes and alerts, and prints latency statistics.

### Run the API and dashboard

```bash
python api/server.py --port 8000
# in another terminal
cd dashboard && npm ci && npm run dev
```

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"camera_id": "CAM_001", "frame_base64": "<base64 JPEG>"}'
# live annotated stream: http://localhost:8000/video_feed?source=path/to/video.mp4
```

The server holds one tracker, so run one server process per camera.

### Docker

```bash
docker compose up -d     # the API service reserves a GPU: needs the NVIDIA Container Toolkit
```

| Service | URL |
|---------|-----|
| API | http://localhost:8000 |
| Grafana | http://localhost:3000 (admin / crashadmin, set in `docker-compose.yml`) |
| Prometheus | http://localhost:9090 |

---

## Training

### Low-disk benchmark (start here)

One command trains and tests the video model on CCD's 1,500 crash clips without writing any frames to disk. Each clip goes through a frozen ResNet18 once and is kept as a 50 × 512 feature array (about 50 KB).

```bash
python scripts/ccd_benchmark.py --ccd-dir Datasets/CarCrash/videos
```

It expects CCD's `Crash-1500/` and `Crash-1500.txt`. The question it asks: given 1 second of video from before the accident, does the accident start within the next second? Clips cut from the same YouTube video stay in the same split.

CCD's normal clips are not used. They come from BDD100K and the crash clips from YouTube, so crash-vs-normal scores mostly measure the source: a classifier that sees only the first frame reaches AP 0.98.

The main number is time-matched AUROC, which compares only windows taken at the same clip time. Accidents in CCD always start 3.0 to 4.9 s into the clip, so elapsed time alone scores well on ordinary AP; on the time-matched score it gets exactly 0.5. Results go to `results/ccd_benchmark/results.json`. The weights it saves (`mstt_ccd.pt`) load into `train_fusion.py` if copied to `checkpoints/crash_predictor/best.pt`.

To score the tracking + time-to-collision rule on the same test, with no training:

```bash
python scripts/ccd_ttc_benchmark.py --ccd-dir Datasets/CarCrash/videos
```

### Full pipeline

Datasets are not in the repo. `scripts/prepare_datasets.py` expects them under `Datasets/` (paths at the top of the script).

| Dataset | Used for |
|---------|----------|
| [CCD, Car Crash Dataset](https://github.com/Cogito2012/CarCrashDataset) | Crash and normal clips for the temporal and fusion models |
| [KITTI](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d), [BDD100K](https://bdd-data.berkeley.edu/) | Fine-tuning the detector |

```bash
python scripts/prepare_datasets.py --all          # 50-frame .npy clips and train/val/test manifests
python scripts/train_detection.py                 # YOLOv8 on KITTI (optional, COCO weights work)
python scripts/train_crash_predictor.py           # ResNet18 + MSTT-CA on CCD clips
python scripts/train_st_gnn.py                    # ST-GNN on simulated vehicle graphs
python scripts/train_fusion.py                    # full model, starts from the two checkpoints above
python scripts/export_onnx.py                     # ONNX + check against PyTorch
```

All training scripts run on CPU too (slowly); mixed precision turns on only on CUDA.

### Evaluate

```bash
python scripts/make_eval_list.py --crash-dir Datasets/ccd/crash --normal-dir Datasets/ccd/normal --limit 50
python scripts/evaluate_videos.py --config configs/inference_config.yaml --test-data data/eval_ccd.json --output results/eval
```

A clip counts as detected at its first alert. The script reports precision, recall, F1, how many seconds before the crash frame the alert came, and per-frame latency.

---

## Known limitations

These are the honest gaps, and the next things to fix.

- **The graph branch has no real data yet.** CCD clips have no per-vehicle tracks, so the fusion model is trained with simulated background traffic as its graph input. Until ByteTrack graphs are extracted from the clips, the crash signal comes from video only. An earlier version built that simulated graph from the clip's label, which leaked the answer into the input; that is fixed and covered by a test.
- **Graph units differ.** Simulated graphs are in metres; live graphs from the camera are in pixels. Real graphs from the same camera will fix both this and the point above.
- **TTC is on screen, not on the road.** Without camera calibration, closing speed is in pixels per second, and two cars at different depths can look like they overlap.
- **The crash frame in the evaluation list is estimated** at 80% of each clip until CCD's own accident-frame annotations are read in.
- **MC Dropout covers the final head only**, so its uncertainty does not reflect uncertainty in the backbone or transformer.

## Roadmap

- [x] YOLOv8 detection and ByteTrack tracking
- [x] Time-to-collision warning with tests
- [x] MSTT-CA, ST-GNN and fusion model with MC Dropout
- [x] FastAPI server, Prometheus metrics, React dashboard
- [x] ONNX export with an output check
- [ ] Extract ByteTrack vehicle graphs from CCD clips and retrain fusion on them
- [ ] Use CCD accident-frame annotations in the evaluation list
- [x] Low-disk CCD train/test script with a held-out split
- [ ] Report its results in this README
- [ ] Camera calibration so TTC is in metres and seconds
- [ ] TensorRT FP16/INT8 engine timed on a Jetson
- [ ] CARLA synthetic crashes for rare scenarios

## Project structure

```
CRASH/
├── api/server.py                 FastAPI server
├── inference/
│   ├── pipeline.py               frame-by-frame pipeline and CLI
│   └── motion.py                 velocity and time-to-collision
├── models/
│   ├── temporal/mstt_transformer.py
│   ├── graph/st_gnn.py           torch-geometric version of the GNN (not used by the pipeline)
│   └── utils/                    losses and metrics
├── scripts/                      data prep, training, export, evaluation
├── configs/                      inference, training and dataset settings
├── tests/                        pytest suite (motion, model, pipeline, API)
├── dashboard/                    React + Vite dashboard
├── deployment/                   Dockerfile, Prometheus, Grafana, Kubernetes
├── docs/paper_template.tex       draft write-up, no results yet
└── docker-compose.yml
```

---

> ⚠️ **Safety notice**: this is a research prototype. It must not be the only basis for any safety decision.
