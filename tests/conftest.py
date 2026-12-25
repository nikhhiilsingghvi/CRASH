import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def make_config(tmp_path):
    """Inference config with no detector weights and a short sequence, for fast tests."""
    with open(ROOT / 'configs' / 'inference_config.yaml') as f:
        config = yaml.safe_load(f)
    config['models']['detection'] = str(tmp_path / 'missing_detector.pt')
    config['models']['fusion'] = str(tmp_path / 'missing_fusion.pt')
    config['edge']['device'] = 'cpu'
    config['cloud']['temporal']['sequence_length'] = 4
    config['cloud'].setdefault('bayesian', {})['mc_samples'] = 3

    def write(**models):
        config['models'].update({k: str(v) for k, v in models.items()})
        path = tmp_path / 'inference_config.yaml'
        path.write_text(yaml.safe_dump(config))
        return path
    return write


@pytest.fixture
def test_config(tmp_path):
    return make_config(tmp_path)
