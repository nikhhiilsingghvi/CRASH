"""
Low-disk CCD benchmark: train and test the video crash model in one command
==========================================================================
Uses a balanced subset of the Car Crash Dataset (CCD) and never stores
frames. Each clip is decoded, passed once through a frozen ImageNet ResNet18,
and kept only as a 50 x 512 float16 feature array (about 50 KB a clip), so
600 clips need about 30 MB on top of the videos themselves.

It then trains the MSTT-CA temporal transformer on those features, tests it
on clips it never saw, and writes:

  results/ccd_benchmark/results.json      all metrics and settings
  results/ccd_benchmark/mstt_ccd.pt       weights; train_fusion.py can start from them
                                          (copy to checkpoints/crash_predictor/best.pt)

Splits are by source YouTube video for crash clips (CCD cuts several clips
from one YouTube video, so a clip-level split would put near-copies in both
train and test) and by clip for normal clips.

Metrics on the held-out test set:
  - clip level: AP, AUROC, precision / recall / F1 at --threshold
  - early warning: on crash clips, seconds between the first frame whose
    running score passes --threshold and the first labelled accident frame
    (mean time-to-accident, mTTA), and the share of crash clips warned before
    the accident
  - crash clips only: frame-level AP of the running score against CCD's
    per-frame accident labels. Crash and normal clips come from different
    sources (YouTube vs BDD100K), so this number checks the model reacts to
    the accident and not just to which source a clip came from.

Usage (CCD laid out as CarCrash/videos/{Crash-1500,Normal,Crash-1500.txt}):
  python scripts/ccd_benchmark.py --ccd-dir Datasets/CarCrash/videos --clips-per-class 300

Rough cost: 600 clips x 50 frames = 30,000 ResNet18 passes. Minutes on a GPU,
roughly 15-40 minutes on a laptop CPU. Training on the cached features takes
a few minutes either way.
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


# ─── CCD annotations ─────────────────────────────────────────────────────────
def parse_crash_annotations(path: Path) -> dict:
    """
    Read Crash-1500.txt. Returns {vidname: {"onset": first accident frame or None,
    "group": source YouTube video id (falls back to vidname)}}.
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
        annotations[vidname] = {"onset": onset, "labels": labels, "group": group}
    return annotations


def make_splits(crash: list, normal: list, annotations: dict, seed: int,
                fractions=(0.7, 0.15, 0.15)) -> dict:
    """Split crash clips by YouTube group and normal clips by clip; returns name -> split."""
    rng = random.Random(seed)
    splits = {}

    groups = defaultdict(list)
    for name in crash:
        groups[annotations.get(name, {}).get("group", name)].append(name)
    group_ids = sorted(groups)
    rng.shuffle(group_ids)
    _assign([groups[g] for g in group_ids], fractions, splits, "crash")

    normal = sorted(normal)
    rng.shuffle(normal)
    _assign([[n] for n in normal], fractions, splits, "normal")
    return splits


def _assign(buckets, fractions, splits, kind):
    """Give each bucket to the split furthest below its target share."""
    total = sum(len(b) for b in buckets)
    names = ("train", "val", "test")
    targets = [f * total for f in fractions]
    counts = [0, 0, 0]
    for bucket in buckets:
        i = max(range(3), key=lambda k: (targets[k] - counts[k], -k))
        counts[i] += len(bucket)
        for name in bucket:
            splits[(kind, name)] = names[i]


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
    for i, (kind, name, path) in enumerate(items, 1):
        out = cache_dir / f"{kind}_{name}.npy"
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


def load_split(rows, cache_dir):
    x = np.stack([np.load(cache_dir / f"{r['kind']}_{r['name']}.npy") for r in rows]).astype(np.float32)
    y = np.array([1 if r['kind'] == 'crash' else 0 for r in rows])
    return torch.from_numpy(x), torch.from_numpy(y)


def train(model, train_xy, val_xy, args, device):
    x, y = train_xy
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_ap, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(x))
        total = 0.0
        for i in range(0, len(x), args.batch):
            idx = order[i:i + args.batch]
            # Train on a random prefix so the running score at test time is
            # something the model has seen: it must warn from partial clips.
            length = random.randint(args.min_prefix, CLIP_LEN)
            logits = model(x[idx, :length].to(device))["logits"]
            loss = F.cross_entropy(logits, y[idx].to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        val_scores = clip_scores(model, val_xy[0], device)
        val_ap = average_precision(val_xy[1].numpy(), val_scores)
        print(f"  epoch {epoch:>2}/{args.epochs}  loss {total / len(x):.4f}  val AP {val_ap:.3f}")
        if val_ap > best_ap:
            best_ap = val_ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best_ap


@torch.no_grad()
def clip_scores(model, x, device, length=CLIP_LEN):
    model.eval()
    out = []
    for i in range(0, len(x), 64):
        out.append(model(x[i:i + 64, :length].to(device))["probabilities"][:, 1].cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def running_scores(model, x, device, start=1):
    """Crash probability after each frame t, using only frames 0..t (causal)."""
    return np.stack([clip_scores(model, x, device, t) for t in range(start, CLIP_LEN + 1)], axis=1)


# ─── Metrics ─────────────────────────────────────────────────────────────────
def average_precision(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s)) if len(set(y.tolist())) > 1 else float('nan')


def evaluate(model, test_xy, test_rows, annotations, args, device):
    from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
    x, y = test_xy
    y_np = y.numpy()
    scores = clip_scores(model, x, device)
    preds = (scores >= args.threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_np, preds, average='binary', zero_division=0)

    running = running_scores(model, x, device)           # (N, 50): score after frames 1..50
    warn_times, warned_before, frame_scores, frame_labels = [], 0, [], []
    crash_with_onset = 0
    for i, row in enumerate(test_rows):
        if row['kind'] != 'crash':
            continue
        ann = annotations.get(row['name'])
        if not ann or ann['onset'] is None:
            continue
        crash_with_onset += 1
        above = np.nonzero(running[i] >= args.threshold)[0]
        if len(above) and above[0] < ann['onset']:
            warned_before += 1
            warn_times.append((ann['onset'] - above[0]) / FPS)
        labels = ann['labels'][:CLIP_LEN]
        frame_scores.extend(running[i][:len(labels)].tolist())
        frame_labels.extend(labels)

    frame_ap = (average_precision(np.array(frame_labels), np.array(frame_scores))
                if frame_labels else float('nan'))
    return {
        "test_clips": int(len(y_np)),
        "test_crash_clips": int(y_np.sum()),
        "clip_level": {
            "average_precision": average_precision(y_np, scores),
            "auroc": float(roc_auc_score(y_np, scores)) if len(set(y_np.tolist())) > 1 else float('nan'),
            "threshold": args.threshold,
            "precision": float(p), "recall": float(r), "f1": float(f1),
        },
        "early_warning": {
            "crash_clips_with_accident_labels": crash_with_onset,
            "warned_before_accident": warned_before,
            "share_warned_before_accident": warned_before / crash_with_onset if crash_with_onset else float('nan'),
            "mean_time_to_accident_s": float(np.mean(warn_times)) if warn_times else float('nan'),
        },
        "crash_clips_only_frame_ap": frame_ap,
    }


# ─── Main ────────────────────────────────────────────────────────────────────
def main(argv=None):
    ap = argparse.ArgumentParser(description="Low-disk CCD train and test for the video crash model")
    ap.add_argument("--ccd-dir", required=True, help="folder with Crash-1500/, Normal/ and Crash-1500.txt")
    ap.add_argument("--crash-dir", help="override the crash clip folder")
    ap.add_argument("--normal-dir", help="override the normal clip folder")
    ap.add_argument("--annotations", help="override the path to Crash-1500.txt")
    ap.add_argument("--clips-per-class", type=int, default=300)
    ap.add_argument("--output", default="results/ccd_benchmark")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--min-prefix", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--image-size", type=int, default=224, help="smaller is faster but loses detail")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-pretrained", action="store_true", help=argparse.SUPPRESS)  # tests only
    args = ap.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    ccd = Path(args.ccd_dir)
    crash_dir = Path(args.crash_dir or ccd / "Crash-1500")
    normal_dir = Path(args.normal_dir or ccd / "Normal")
    ann_path = Path(args.annotations or ccd / "Crash-1500.txt")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    annotations = parse_crash_annotations(ann_path) if ann_path.exists() else {}
    if not annotations:
        print(f"Warning: no accident-frame labels at {ann_path}; early-warning metrics will be empty")

    rng = random.Random(args.seed)
    crash = sorted(p.stem for p in crash_dir.glob("*.mp4"))
    normal = sorted(p.stem for p in normal_dir.glob("*.mp4"))
    if not crash or not normal:
        sys.exit(f"Need .mp4 clips in {crash_dir} and {normal_dir}")
    crash = sorted(rng.sample(crash, min(args.clips_per_class, len(crash))))
    normal = sorted(rng.sample(normal, min(args.clips_per_class, len(normal))))
    splits = make_splits(crash, normal, annotations, args.seed)
    rows = [{"kind": k, "name": n, "split": splits[(k, n)]} for k, n in sorted(splits)]
    print(f"Clips: {len(crash)} crash, {len(normal)} normal on {device}")

    print("1. Caching ResNet18 features (no frames are written to disk)")
    encoder = FrameEncoder(device, pretrained=not args.no_pretrained, size=args.image_size)
    items = [("crash", n, crash_dir / f"{n}.mp4") for n in crash] + \
            [("normal", n, normal_dir / f"{n}.mp4") for n in normal]
    cache = out / "features"
    build_cache(items, encoder, cache)
    del encoder

    by_split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    data = {s: load_split(r, cache) for s, r in by_split.items()}
    print("   " + ", ".join(f"{s}: {len(r)}" for s, r in by_split.items()))

    print("2. Training MSTT-CA")
    model = make_model(args).to(device)
    best_val_ap = train(model, data["train"], data["val"], args, device)

    print("3. Testing on held-out clips")
    results = evaluate(model, data["test"], by_split["test"], annotations, args, device)
    results.update({
        "dataset": "CCD (Car Crash Dataset), balanced subset",
        "clips_per_class": args.clips_per_class,
        "split_sizes": {s: len(r) for s, r in by_split.items()},
        "best_val_average_precision": best_val_ap,
        "settings": {k: v for k, v in vars(args).items() if k not in ("no_pretrained",)},
        "date": time.strftime("%Y-%m-%d"),
    })
    (out / "results.json").write_text(json.dumps(results, indent=2))
    torch.save({"model_state_dict": {f"mstt.{k}": v for k, v in model.state_dict().items()},
                "source": "scripts/ccd_benchmark.py", "results": results}, out / "mstt_ccd.pt")

    c, e = results["clip_level"], results["early_warning"]
    print(f"\nTest set: {results['test_clips']} clips ({results['test_crash_clips']} crash)")
    print(f"  AP {c['average_precision']:.3f}  AUROC {c['auroc']:.3f}  "
          f"P {c['precision']:.3f}  R {c['recall']:.3f}  F1 {c['f1']:.3f}  (threshold {c['threshold']})")
    print(f"  Warned before the accident: {e['warned_before_accident']}/{e['crash_clips_with_accident_labels']} crash clips, "
          f"mean {e['mean_time_to_accident_s']:.2f} s early")
    print(f"  Crash-clips-only frame AP: {results['crash_clips_only_frame_ap']:.3f}")
    print(f"Saved {out / 'results.json'} and {out / 'mstt_ccd.pt'}")
    return results


if __name__ == "__main__":
    main()
