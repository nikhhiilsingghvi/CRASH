from inference.motion import time_to_collision, update_motion


def box(track_id, x, y=0.0):
    return {'track_id': track_id, 'bbox': [x, y, 10.0, 10.0]}


def run(positions):
    history, tracks = {}, []
    for frame, (xa, xb, yb) in enumerate(positions):
        tracks = [update_motion(history, box(1, xa), frame * 0.1),
                  update_motion(history, box(2, xb, yb), frame * 0.1)]
    return tracks


def test_head_on_pair_gets_a_countdown():
    # gap between centres is 100 px after three frames, closing at 100 px/s, radius 10 px
    tracks = run([(0, 120, 0), (5, 115, 0), (10, 110, 0)])
    assert abs(tracks[0]['vx'] - 50) < 1e-6
    assert abs(time_to_collision(tracks) - 0.9) < 1e-6


def test_no_warning_when_parting_passing_or_new():
    assert time_to_collision(run([(10, 110, 0), (5, 115, 0), (0, 120, 0)])) is None
    assert time_to_collision(run([(0, 120, 50), (5, 115, 50), (10, 110, 50)])) is None
    assert time_to_collision(run([(0, 120, 0), (5, 115, 0)])) is None
