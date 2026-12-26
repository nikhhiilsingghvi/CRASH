import numpy as np

from inference.motion import update_motion
from inference.pipeline import CrashDetectionPipeline
from scripts.ccd_ttc_benchmark import rule_scores


def test_rule_scores_rise_as_two_cars_close():
    history, frames = {}, []
    for i in range(12):
        frames.append([update_motion(history, {'track_id': k, 'bbox': [x, 0.0, 10.0, 10.0]}, i / 10)
                       for k, x in ((1, 5.0 * i), (2, 200.0 - 5 * i))])
    rows = np.array([[0, 9, 0], [0, 11, 1]])
    now, window = rule_scores([frames], rows)
    assert 0 < now[0] < now[1]
    assert (window >= now).all()
    assert (rule_scores([[[]] * 12], rows)[0] == 0).all()      # nothing tracked, no warning


def test_reset_keeps_one_tracker_update_per_frame(test_config):
    pipeline = CrashDetectionPipeline(str(test_config()))
    calls = []

    class Tracker:
        def reset(self):
            calls.append('reset')

    class Model:
        class predictor:
            trackers = [Tracker()]

    pipeline.detector_model = Model()
    predictor = Model.predictor
    pipeline.track_history[1] = {'t': 0}
    pipeline.reset()
    assert calls == ['reset'] and not pipeline.track_history
    assert pipeline.detector_model.predictor is predictor
