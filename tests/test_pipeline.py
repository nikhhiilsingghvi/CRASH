import numpy as np
import torch

from inference.pipeline import CrashDetectionPipeline
from scripts.train_fusion import CrashPredictionSystem


class ConvergingCars:
    """Stands in for YOLO + ByteTrack: two cars driving at each other."""
    def __init__(self):
        self.frame = 0

    def __call__(self, frame):
        gap = 300 - 20 * self.frame
        self.frame += 1
        return [
            {'bbox': [100.0, 200.0, 40.0, 40.0], 'confidence': 0.9, 'class': 'car', 'track_id': 1},
            {'bbox': [100.0 + gap, 200.0, 40.0, 40.0], 'confidence': 0.9, 'class': 'car', 'track_id': 2},
        ]


def blank():
    return np.zeros((240, 320, 3), dtype=np.uint8)


def test_runs_without_any_weights(test_config):
    pipeline = CrashDetectionPipeline(str(test_config()))
    result = pipeline.process_frame(blank(), timestamp=0.0)
    assert result['detections'] == []
    assert result['risk_level'] == 'none'
    assert result['alert'] is None


def test_closing_cars_raise_a_time_to_collision_alert(test_config):
    pipeline = CrashDetectionPipeline(str(test_config()))
    pipeline._detect = ConvergingCars()
    results = [pipeline.process_frame(blank(), timestamp=i / 10) for i in range(4)]
    assert results[1]['time_to_collision'] is None  # needs three sightings first
    last = results[-1]
    # gap between box edges is 200 px, closing at 200 px/s, so contact in about 1 s
    assert 0.5 < last['time_to_collision'] < 1.5
    assert last['risk_level'] == 'high'
    assert last['alert']['time_to_collision'] == last['time_to_collision']


def test_fusion_model_runs_once_the_buffer_is_full(test_config, tmp_path):
    torch.manual_seed(0)
    model = CrashPredictionSystem(d_model=256, n_heads=8, n_layers=4, pretrained_backbone=False)
    ckpt = tmp_path / 'fusion.pt'
    torch.save({'model_state_dict': model.state_dict()}, ckpt)

    pipeline = CrashDetectionPipeline(str(test_config(fusion=ckpt)))
    pipeline._detect = ConvergingCars()
    results = [pipeline.process_frame(blank(), timestamp=i / 10) for i in range(4)]
    assert 'uncertainty' not in results[2]          # buffer not full yet
    last = results[3]
    assert 0.0 <= last['crash_probability'] <= 1.0
    assert last['uncertainty'] >= 0.0
