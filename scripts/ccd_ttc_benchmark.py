"""
Score the tracking + time-to-collision rule on the CCD crash-only test
=====================================================================
Same windows, labels and metrics as scripts/ccd_benchmark.py, but nothing is
trained: YOLOv8 + ByteTrack + inference/motion.py run exactly as in the pipeline.
Because there is no training, every crash clip can be used for testing.

Two scores per 1-second window (higher = more urgent, 0 = no warning):
  rule_now     1 / time-to-collision at the window's last frame
  rule_window  1 / shortest time-to-collision at any frame in the window

The tracker starts at the first frame of the clip, so it may use more than the
last second. Time-matched AUROC compares equal clip times, so that is fair.

Per-frame tracks are cached in <output>/tracks (one small JSON per clip, frames
before the accident only).

Usage:
  python scripts/ccd_ttc_benchmark.py --ccd-dir Datasets/CarCrash/videos
"""

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inference.motion import time_to_collision
from scripts.ccd_benchmark import (FPS, WINDOW, make_splits, make_windows,
                                   parse_crash_annotations, time_matched_auroc)

_pipeline = None


def _start_worker(config):
    global _pipeline
    from inference.pipeline import CrashDetectionPipeline
    _pipeline = CrashDetectionPipeline(config)


def _track_clip(job):
    video, onset, out = job
    _pipeline.reset()
    cap = cv2.VideoCapture(str(video))
    frames = []
    for i in range(onset):
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"{video} ended at frame {i}, before its accident at {onset}")
        frames.append(_pipeline._track(_pipeline._detect(frame), i / FPS))
    cap.release()
    out.write_text(json.dumps(frames))


def rule_scores(tracks_per_clip, rows):
    """(score at the last frame, highest score in the window) for every window."""
    urgency = []
    for frames in tracks_per_clip:
        ttc = [time_to_collision(tracks) for tracks in frames]
        urgency.append(np.array([0.0 if t is None else 1 / max(t, 1e-3) for t in ttc]))
    now = np.array([urgency[c][t] for c, t, _ in rows])
    window = np.array([urgency[c][t - WINDOW + 1:t + 1].max() for c, t, _ in rows])
    return now, window


def report(rows, scores, groups):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = rows[:, 2]
    return {
        "time_matched_auroc": time_matched_auroc(rows, scores),
        "time_matched_auroc_95ci": time_matched_auroc(rows, scores, groups),
        "pooled_average_precision": float(average_precision_score(y, scores)),
        "pooled_auroc": float(roc_auc_score(y, scores)),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score the time-to-collision rule on CCD crash clips")
    ap.add_argument("--ccd-dir", required=True, help="folder with Crash-1500/ and Crash-1500.txt")
    ap.add_argument("--config", default=str(ROOT / "configs/inference_config.yaml"))
    ap.add_argument("--output", default="results/ccd_ttc")
    ap.add_argument("--workers", type=int, default=3, help="tracking processes; each needs about 1 GB of GPU memory")
    args = ap.parse_args(argv)

    ccd, out = Path(args.ccd_dir), Path(args.output)
    (out / "tracks").mkdir(parents=True, exist_ok=True)
    annotations = parse_crash_annotations(ccd / "Crash-1500.txt")
    names = sorted(p.stem for p in (ccd / "Crash-1500").glob("*.mp4")
                   if annotations.get(p.stem, {}).get("onset") is not None)

    cache = {n: out / "tracks" / f"{n}.json" for n in names}
    jobs = [(ccd / "Crash-1500" / f"{n}.mp4", annotations[n]["onset"], cache[n])
            for n in names if not cache[n].exists()]            # resumable
    start = time.time()
    if jobs:
        with Pool(min(args.workers, len(jobs)), _start_worker, (args.config,)) as pool:
            for i, _ in enumerate(pool.imap_unordered(_track_clip, jobs), 1):
                if i % 100 == 0 or i == len(jobs):
                    print(f"  tracked {i}/{len(jobs)} clips ({i / (time.time() - start):.1f} clips/s)", flush=True)

    tracks = [json.loads(cache[n].read_text()) for n in names]
    rows = make_windows(names, annotations)
    now, window = rule_scores(tracks, rows)
    groups = np.array([annotations[names[c]]["group"] for c in rows[:, 0]])
    ego = np.array([annotations[names[c]]["ego"] for c in rows[:, 0]])

    subsets = {"all_clips": np.ones(len(rows), bool), "filming_car_in_crash": ego, "other_cars_crash": ~ego}
    for seed in (42, 1, 2):                                       # the video model's test clips
        splits = make_splits(names, annotations, seed)
        subsets[f"test_split_seed_{seed}"] = np.array([splits[names[c]] == "test" for c in rows[:, 0]])

    results = {"date": time.strftime("%Y-%m-%d"), "clips": len(names)}
    print(f"{'windows from':<24}{'score':<14}{'time-matched AUROC (95%)':<28}{'pooled AP':<11}{'elapsed AP':<12}chance AP")
    for label, keep in subsets.items():
        r, g = rows[keep], groups[keep]
        elapsed = report(r, r[:, 1].astype(float), g)
        results[label] = {
            "windows": int(keep.sum()), "chance_average_precision": float(r[:, 2].mean()),
            "baseline_elapsed_time": elapsed,
            "rule_now": report(r, now[keep], g), "rule_window": report(r, window[keep], g),
            "warning_rate_accident_within_1s": float((window[keep][r[:, 2] == 1] > 0).mean()),
            "warning_rate_accident_later": float((window[keep][r[:, 2] == 0] > 0).mean()),
        }
        for rule in ("rule_now", "rule_window"):
            m = results[label][rule]
            low, high = m["time_matched_auroc_95ci"]
            auroc = f"{m['time_matched_auroc']:.3f} ({low:.3f}-{high:.3f})"
            print(f"{label:<24}{rule:<14}{auroc:<28}{m['pooled_average_precision']:<11.3f}"
                  f"{elapsed['pooled_average_precision']:<12.3f}{r[:, 2].mean():.3f}")
        print(f"{'':<24}warns in {results[label]['warning_rate_accident_within_1s']:.0%} of windows with the accident "
              f"within 1 s, {results[label]['warning_rate_accident_later']:.0%} of earlier ones")
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"Saved {out / 'results.json'}")
    return results


if __name__ == "__main__":
    main()
