import cv2
import numpy as np

from scripts.ccd_benchmark import main, make_splits, parse_crash_annotations


def test_parses_ccd_annotation_lines(tmp_path):
    path = tmp_path / 'Crash-1500.txt'
    path.write_text('000001,[0, 0, 0, 1, 1],001234,987,Day,Normal,1\n'
                    '000002,[0, 0, 0, 0, 0],000010,987,Night,Rainy,0\n')
    ann = parse_crash_annotations(path)
    assert ann['000001']['onset'] == 3
    assert ann['000001']['group'] == '987'
    assert ann['000002']['onset'] is None


def test_clips_from_one_youtube_video_stay_in_one_split():
    crash = [f'{i:06d}' for i in range(30)]
    annotations = {name: {'group': str(i // 3)} for i, name in enumerate(crash)}
    splits = make_splits(crash, [f'n{i}' for i in range(30)], annotations, seed=0)
    for g in range(10):
        assert len({splits[('crash', n)] for n in crash if annotations[n]['group'] == str(g)}) == 1
    assert {splits[k] for k in splits} == {'train', 'val', 'test'}


def test_runs_end_to_end_on_tiny_clips(tmp_path):
    lines = []
    for kind in ('Crash-1500', 'Normal'):
        (tmp_path / kind).mkdir()
        for i in range(1, 9):
            w = cv2.VideoWriter(str(tmp_path / kind / f'{i:06d}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 48))
            for t in range(50):
                w.write(np.full((48, 64, 3), 40 + (150 if kind == 'Crash-1500' and t > 30 else 0), np.uint8))
            w.release()
            if kind == 'Crash-1500':
                lines.append(f"{i:06d},[{', '.join(['0'] * 31 + ['1'] * 19)}],0,{i},Day,Normal,0")
    (tmp_path / 'Crash-1500.txt').write_text('\n'.join(lines))
    out = tmp_path / 'out'
    results = main(['--ccd-dir', str(tmp_path), '--clips-per-class', '8', '--epochs', '1',
                    '--image-size', '32', '--d_model', '32', '--n_heads', '4', '--n_layers', '1',
                    '--no-pretrained', '--device', 'cpu', '--output', str(out)])
    assert (out / 'results.json').exists() and (out / 'mstt_ccd.pt').exists()
    assert sum(results['split_sizes'].values()) == 16
    assert results['test_clips'] > 0
