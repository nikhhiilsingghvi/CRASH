"""
Low-disk CCD benchmark: does the video model see a crash coming?
================================================================
Uses only the crash clips of the Car Crash Dataset (CCD). Its normal clips come
from another source (BDD100K, not YouTube), so a crash-vs-normal score mostly
measures which source a clip came from: the first frame alone gets AP 0.98.

The task instead: given 1 second of video from before the accident, does the
accident start within the next second? Early and late windows come from the same
videos, and the model sees only the window, not how far into the clip it is.

Frames are never stored. Each clip goes once through a frozen ImageNet ResNet18
and is kept as a 50 x 512 float16 array (about 50 KB). It then trains the MSTT-CA
temporal transformer on windows of those features and writes:

  results/ccd_benchmark/results.json      all metrics and settings
  results/ccd_benchmark/mstt_ccd.pt       weights; train_fusion.py can start from them
                                          (copy to checkpoints/crash_predictor/best.pt)

Clips cut from one YouTube video always stay in one split.

Metrics on the held-out test videos:
  - time-matched AUROC (the main number): compares only windows taken at the same
    clip time, one with the accident within a second and one without. Knowing the
    elapsed time is worth nothing here: both baselines score exactly 0.5. The 95%
    interval resamples whole YouTube videos.
  - pooled AP and AUROC over all windows, next to chance and to a baseline that
    scores each window by elapsed time only. CCD accidents always start 3.0-4.9 s
    into the clip, so that baseline is strong.

Usage (CCD laid out as CarCrash/videos/{Crash-1500,Crash-1500.txt}):
  python scripts/ccd_benchmark.py --ccd-dir Datasets/CarCrash/videos
"""

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.temporal.mstt_transformer import MSTT_CA

FPS = 10        # CCD clips are 50 frames at 10 fps
CLIP_LEN = 50
WINDOW = 10      # frames the model sees
HORIZON = 10     # positive if the accident starts within this many frames


# ─── CCD annotations ─────────────────────────────────────────────────────────
def parse_crash_annotations(path: Path) -> dict:
    """
    Read Crash-1500.txt. Returns {vidname: {"onset": first accident frame or None,
    "group": source YouTube video id (falls back to vidname),
    "ego": whether the filming car is in the accident}}.
    Each line holds the video name, a [0, 0, ..., 1] list of per-frame labels,
    then start frame, YouTube id, timing, weather and ego-involvement.
    """
    annotations = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        match = re.search(r'\[([\d,\s]+)\]', line)
        if not match:
            continue
        vidname = line[:match.start()].strip(' ,')
        labels = [int(v) for v in re.findall(r'\d', match.group(1))]
        rest = [p.strip() for p in line[match.end():].split(',') if p.strip()]
        group = rest[1] if len(rest) > 1 else vidname
        onset = labels.index(1) if 1 in labels else None
        annotations[vidname] = {"onset": onset, "labels": labels, "group": group,
                                "ego": rest[-1:] == ["Yes"]}
    return annotations


def make_splits(crash: list, annotations: dict, seed: int, fractions=(0.7, 0.15, 0.15)) -> dict:
    """Split crash clips by YouTube group; returns name -> split."""
    groups = defaultdict(list)
    for name in crash:
        groups[annotations[name]["group"]].append(name)
    group_ids = sorted(groups)
    random.Random(seed).shuffle(group_ids)
    splits = {}
    _assign([groups[g] for g in group_ids], fractions, splits)
    return splits


def _assign(buckets, fractions, splits):
    """Give each bucket to the split furthest below its target share."""
    total = sum(len(b) for b in buckets)
    names = ("train", "val", "test")
    targets = [f * total for f in fractions]
    counts = [0, 0, 0]
    for bucket in buckets:
        i = max(range(3), key=lambda k: (targets[k] - counts[k], -k))
        counts[i] += len(bucket)
        for name in bucket:
            splits[name] = names[i]


# ─── Feature cache ───────────────────────────────────────────────────────────
class FrameEncoder:
    """Frozen ResNet18 up to global pooling: one 512-d vector per frame."""
    def __init__(self, device, pretrained=True, size=224):
        import torchvision.models as models
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.net = nn.Sequential(*list(net.children())[:-1]).to(device).eval()
        self.device = device
        self.size = size
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_video(self, path: Path) -> np.ndarray:
        cap = cv2.VideoCapture(str(path))
        frames = []
        while len(frames) < CLIP_LEN:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (self.size, self.size))
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        if not frames:
            raise ValueError(f"no frames read from {path}")
        x = torch.from_numpy(np.stack(frames)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.mean) / self.std
        feats = self.net(x).flatten(1)                      # (T, 512)
        if feats.shape[0] < CLIP_LEN:                        # pad short clips with the last frame
            pad = feats[-1:].expand(CLIP_LEN - feats.shape[0], -1)
            feats = torch.cat([feats, pad])
        return feats.cpu().numpy().astype(np.float16)


def build_cache(items, encoder, cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for i, (name, path) in enumerate(items, 1):
        out = cache_dir / f"crash_{name}.npy"
        if not out.exists():                                  # resumable
            np.save(out, encoder.encode_video(path))
        if i % 25 == 0 or i == len(items):
            rate = i / max(time.time() - start, 1e-6)
            print(f"  features: {i}/{len(items)} clips ({rate:.1f} clips/s)")


# ─── Training ────────────────────────────────────────────────────────────────
def make_model(args):
    return MSTT_CA(input_dim=512, d_model=args.d_model, n_heads=args.n_heads,
                   n_layers=args.n_layers, dropout=args.dropout, num_classes=2,
                   short_window=8, medium_window=16, long_window=32)


def make_windows(names, annotations):
    """Rows of (clip index, last frame of the window, label), all ending before the accident."""
    rows = []
    for c, name in enumerate(names):
        onset = annotations[name]["onset"]
        for t in range(WINDOW - 1, onset):
            rows.append((c, t, int(onset - t <= HORIZON)))
    return np.array(rows, dtype=np.int64)   # Windows NumPy 1.x defaults to int32


def load_split(names, annotations, cache_dir, device):
    x = np.stack([np.load(cache_dir / f"crash_{n}.npy") for n in names]).astype(np.float32)
    return torch.from_numpy(x).to(device), make_windows(names, annotations)


def gather(x, rows):
    clip = torch.from_numpy(rows[:, 0]).to(x.device)
    last = torch.from_numpy(rows[:, 1]).to(x.device)
    frames = last[:, None] + torch.arange(1 - WINDOW, 1, device=x.device)
    return x[clip[:, None], frames]                          # (B, WINDOW, 512)


def train(model, train_data, val_data, args):
    x, rows = train_data
    y = torch.from_numpy(rows[:, 2]).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    best, best_state = float('nan'), None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(rows))
        total = 0.0
        for i in range(0, len(rows), args.batch):
            idx = order[i:i + args.batch]
            loss = F.cross_entropy(model(gather(x, rows[idx]))["logits"], y[torch.from_numpy(idx).to(x.device)])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        val = time_matched_auroc(val_data[1], window_scores(model, *val_data))
        print(f"  epoch {epoch:>2}/{args.epochs}  loss {total / len(rows):.4f}  val time-matched AUROC {val:.3f}")
        if best_state is None or val > best:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best


@torch.no_grad()
def window_scores(model, x, rows):
    model.eval()
    return torch.cat([model(gather(x, rows[i:i + 1024]))["probabilities"][:, 1].cpu()
                      for i in range(0, len(rows), 1024)]).numpy()


# ─── Metrics ─────────────────────────────────────────────────────────────────
def time_matched_auroc(rows, scores, groups=None, draws=1000, seed=0):
    """
    AUROC over (positive, negative) pairs whose windows end at the same frame.
    With groups (one id per row), returns the 95% bootstrap interval over groups instead.
    """
    if groups is not None:
        ids, group = np.unique(groups, return_inverse=True)
        wins = np.zeros((len(ids), len(ids)))                # by group of positive, group of negative
        pairs = np.zeros_like(wins)
    won = count = 0.0
    for t in np.unique(rows[:, 1]):
        pos = np.nonzero((rows[:, 1] == t) & (rows[:, 2] == 1))[0]
        neg = np.nonzero((rows[:, 1] == t) & (rows[:, 2] == 0))[0]
        diff = scores[pos][:, None] - scores[neg][None, :]
        win = (diff > 0) + 0.5 * (diff == 0)
        won += win.sum()
        count += win.size
        if groups is not None:
            cell = (group[pos][:, None], group[neg][None, :])
            np.add.at(wins, cell, win)
            np.add.at(pairs, cell, 1)
    if groups is None:
        return float(won / count) if count else float('nan')
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(draws):
        w = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
        total = w @ pairs @ w
        if total:
            stats.append(w @ wins @ w / total)
    return [float(v) for v in np.percentile(stats, [2.5, 97.5])] if stats else [float('nan')] * 2


def evaluate(model, x, rows, names, annotations):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = rows[:, 2]
    groups = np.array([annotations[names[c]]["group"] for c in rows[:, 0]])

    def report(scores):
        return {"time_matched_auroc": time_matched_auroc(rows, scores),
                "pooled_average_precision": float(average_precision_score(y, scores)),
                "pooled_auroc": float(roc_auc_score(y, scores))}

    scores = window_scores(model, x, rows)
    return {
        "test_clips": len(names),
        "test_youtube_videos": len(set(groups)),
        "test_windows": len(rows),
        "model": {**report(scores), "time_matched_auroc_95ci": time_matched_auroc(rows, scores, groups)},
        "baseline_chance": report(np.zeros(len(rows))),
        "baseline_elapsed_time": report(rows[:, 1].astype(float)),
    }


# ─── Main ────────────────────────────────────────────────────────────────────
def main(argv=None):
    ap = argparse.ArgumentParser(description="Low-disk CCD train and test for the video crash model")
    ap.add_argument("--ccd-dir", required=True, help="folder with Crash-1500/ and Crash-1500.txt")
    ap.add_argument("--clips", type=int, help="use a random subset of the crash clips (default: all)")
    ap.add_argument("--output", default="results/ccd_benchmark")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--image-size", type=int, default=224, help="smaller is faster but loses detail; use a new --output")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-pretrained", action="store_true", help=argparse.SUPPRESS)  # tests only
    args = ap.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    ccd = Path(args.ccd_dir)
    crash_dir = ccd / "Crash-1500"
    out = Path(args.output)

    ann_path = ccd / "Crash-1500.txt"
    if not ann_path.exists():
        sys.exit(f"Need the accident-frame labels at {ann_path}")
    annotations = parse_crash_annotations(ann_path)
    crash = sorted(p.stem for p in crash_dir.glob("*.mp4")
                   if annotations.get(p.stem, {}).get("onset") is not None)
    if not crash:
        sys.exit(f"Need labelled .mp4 clips in {crash_dir}")
    if args.clips:
        crash = sorted(random.Random(args.seed).sample(crash, min(args.clips, len(crash))))
    splits = make_splits(crash, annotations, args.seed)
    print(f"Clips: {len(crash)} crash on {device}")

    print("1. Caching ResNet18 features (no frames are written to disk)")
    encoder = FrameEncoder(device, pretrained=not args.no_pretrained, size=args.image_size)
    cache = out / "features"
    build_cache([(n, crash_dir / f"{n}.mp4") for n in crash], encoder, cache)
    del encoder

    by_split = {s: [n for n in crash if splits[n] == s] for s in ("train", "val", "test")}
    data = {s: load_split(names, annotations, cache, device) for s, names in by_split.items()}
    print("   " + ", ".join(f"{s}: {len(n)} clips, {len(data[s][1])} windows" for s, n in by_split.items()))

    print("2. Training MSTT-CA")
    model = make_model(args).to(device)
    best_val = train(model, data["train"], data["val"], args)

    print("3. Testing on held-out videos")
    results = evaluate(model, *data["test"], by_split["test"], annotations)
    results.update({
        "dataset": "CCD (Car Crash Dataset), crash clips only",
        "task": f"accident starts within {HORIZON / FPS:g} s, from the previous {WINDOW / FPS:g} s of video",
        "split_sizes": {s: len(n) for s, n in by_split.items()},
        "best_val_time_matched_auroc": best_val,
        "settings": {k: v for k, v in vars(args).items() if k not in ("no_pretrained",)},
        "date": time.strftime("%Y-%m-%d"),
    })
    (out / "results.json").write_text(json.dumps(results, indent=2))
    torch.save({"model_state_dict": {f"mstt.{k}": v for k, v in model.state_dict().items()},
                "source": "scripts/ccd_benchmark.py", "results": results}, out / "mstt_ccd.pt")

    print(f"\nTest set: {results['test_clips']} clips from {results['test_youtube_videos']} YouTube videos, "
          f"{results['test_windows']} windows")
    print(f"  {'':<14}{'time-matched AUROC':>20}{'pooled AP':>12}{'pooled AUROC':>14}")
    for label, key in (("model", "model"), ("elapsed time", "baseline_elapsed_time"), ("chance", "baseline_chance")):
        r = results[key]
        print(f"  {label:<14}{r['time_matched_auroc']:>20.3f}{r['pooled_average_precision']:>12.3f}{r['pooled_auroc']:>14.3f}")
    low, high = results["model"]["time_matched_auroc_95ci"]
    print(f"  Model time-matched AUROC 95% interval: {low:.3f} to {high:.3f}")
    print(f"Saved {out / 'results.json'} and {out / 'mstt_ccd.pt'}")
    return results


if __name__ == "__main__":
    main()
