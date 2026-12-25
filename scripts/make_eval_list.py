"""
Build the clip list that scripts/evaluate_videos.py reads.

Takes crash and normal clips from the Car Crash Dataset (CCD) folders. The CCD
annotation file gives each crash clip's accident frame; until that is wired in,
the crash frame is estimated at 80% of the clip, so time-to-detect figures
from this list are rough.

Usage:
  python scripts/make_eval_list.py --crash-dir Datasets/ccd/crash \
      --normal-dir Datasets/ccd/normal --limit 50 --output data/eval_ccd.json
"""
import argparse
import json
from pathlib import Path

import cv2


def get_frame_count(path):
    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument('--crash-dir', required=True)
    parser.add_argument('--normal-dir', required=True)
    parser.add_argument('--limit', type=int, default=5, help='clips per class')
    parser.add_argument('--output', default='data/eval_ccd.json')
    args = parser.parse_args()

    crash_videos = sorted(Path(args.crash_dir).glob('*.mp4'))[:args.limit]
    normal_videos = sorted(Path(args.normal_dir).glob('*.mp4'))[:args.limit]
    scenarios = []
    for i, path in enumerate(crash_videos):
        crash_frame = int(get_frame_count(path) * 0.8)
        scenarios.append({
            "name": f"Crash clip {i+1}",
            "video_path": str(path),
            "scenario_type": "crash",
            "weather": "unknown",
            "ground_truth": {"crash_occurred": True, "crash_frame": crash_frame or 50},
        })
    for i, path in enumerate(normal_videos):
        scenarios.append({
            "name": f"Normal clip {i+1}",
            "video_path": str(path),
            "scenario_type": "normal_traffic",
            "weather": "unknown",
            "ground_truth": {"crash_occurred": False, "crash_frame": None},
        })

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scenarios, indent=2))
    print(f"Wrote {len(scenarios)} clips ({len(crash_videos)} crash, {len(normal_videos)} normal) to {out}")


if __name__ == '__main__':
    main()
