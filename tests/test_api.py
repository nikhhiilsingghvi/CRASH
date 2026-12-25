import base64
import os

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import make_config


@pytest.fixture(scope='module')
def client(tmp_path_factory):
    # the server builds its pipeline when it is imported, so set the config first
    os.environ['CRASH_CONFIG'] = str(make_config(tmp_path_factory.mktemp('api'))())
    import api.server
    return TestClient(api.server.app)


def jpeg():
    return base64.b64encode(cv2.imencode('.jpg', np.zeros((120, 160, 3), np.uint8))[1]).decode()


def test_health(client):
    assert client.get('/health').json()['status'] == 'healthy'


def test_predict_returns_a_risk_level(client):
    body = client.post('/predict', json={'camera_id': 'cam', 'frame_base64': jpeg()}).json()
    assert body['camera_id'] == 'cam'
    assert body['risk_level'] == 'none'
    assert body['num_vehicles'] == 0


@pytest.mark.parametrize('frame', ['!!not base64!!', base64.b64encode(b'not an image').decode()])
def test_bad_frames_are_client_errors(client, frame):
    assert client.post('/predict', json={'camera_id': 'cam', 'frame_base64': frame}).status_code == 400


def test_metrics_and_prometheus(client):
    client.post('/predict', json={'camera_id': 'cam', 'frame_base64': jpeg()})
    assert client.get('/metrics').json()['total_predictions'] >= 1
    assert 'crash_api_predictions' in client.get('/prometheus').text
