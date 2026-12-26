import cv2
import numpy as np

from scripts.ccd_benchmark import main, make_splits, make_windows, parse_crash_annotations, time_matched_auroc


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
    splits = make_splits(crash, annotations, seed=0)
    for g in range(10):
        assert len({splits[n] for n in crash if annotations[n]['group'] == str(g)}) == 1
    assert set(splits.values()) == {'train', 'val', 'test'}


def test_windows_end_before_the_accident():
    rows = make_windows(['a'], {'a': {'onset': 30}})
    assert rows[:, 1].tolist() == list(range(9, 30))
    assert rows[rows[:, 2] == 1, 1].tolist() == list(range(20, 30))   # accident within 10 frames


def test_time_matched_auroc_ignores_elapsed_time():
    names = [str(i) for i in range(20)]
    rows = make_windows(names, {n: {'onset': 30 + i} for i, n in enumerate(names)})
    assert time_matched_auroc(rows, rows[:, 1].astype(float)) == 0.5
    assert time_matched_auroc(rows, rows[:, 2].astype(float)) == 1.0
    assert time_matched_auroc(rows, rows[:, 2].astype(float), groups=rows[:, 0]) == [1.0, 1.0]


def test_runs_end_to_end_on_tiny_clips(tmp_path):
    lines = []
    (tmp_path / 'Crash-1500').mkdir()
    for i in range(1, 17):
        onset = 30 + i
        w = cv2.VideoWriter(str(tmp_path / 'Crash-1500' / f'{i:06d}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 48))
        for t in range(50):
            w.write(np.full((48, 64, 3), 40 + 3 * t, np.uint8))
        w.release()
        lines.append(f"{i:06d},[{', '.join(['0'] * onset + ['1'] * (50 - onset))}],0,{i},Day,Normal,0")
    (tmp_path / 'Crash-1500.txt').write_text('\n'.join(lines))
    out = tmp_path / 'out'
    results = main(['--ccd-dir', str(tmp_path), '--epochs', '1',
                    '--image-size', '32', '--d_model', '32', '--n_heads', '4', '--n_layers', '1',
                    '--no-pretrained', '--device', 'cpu', '--output', str(out)])
    assert (out / 'results.json').exists() and (out / 'mstt_ccd.pt').exists()
    assert sum(results['split_sizes'].values()) == 16
    assert results['baseline_elapsed_time']['time_matched_auroc'] == 0.5
