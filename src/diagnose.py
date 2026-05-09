"""
diagnose.py — Scene Bias Diagnostics for UCF-101

Evaluates a checkpoint on three test variants:
  1. rgb         — normal full frames (control)
  2. person_only — background replaced with grey, only person visible
  3. bg_only     — person replaced with grey, only background visible

Outputs are named after the checkpoint so nothing ever gets overwritten:
  results/baseline_summary.txt      \
  results/baseline_perclass.csv      >  when run with baseline_best.pth
  results/baseline_bias.csv         /
  results/debiased_summary.txt      \
  results/debiased_perclass.csv      >  when run with debiased_best.pth
  results/debiased_bias.csv         /

Run:
  python src/diagnose.py                            # defaults to baseline
  python src/diagnose.py --ckpt baseline_best.pth
  python src/diagnose.py --ckpt debiased_best.pth
"""

import os
import sys
import argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from collections import defaultdict

try:
    from src.dataset import UCF101Dataset, get_transforms
    from src.model import get_model
except ModuleNotFoundError:
    from dataset import UCF101Dataset, get_transforms
    from model import get_model

# ── Paths ──────────────────────────────────────────────────────────────
DATA_ROOT  = os.path.expanduser('~/FCV_PROJECT/data/UCF101/UCF-101')
SPLIT_ROOT = os.path.expanduser(
    '~/FCV_PROJECT/data/UCF101TrainTestSplits-RecognitionTask/ucfTrainTestlist')
CKPT_DIR   = os.path.expanduser('~/FCV_PROJECT/checkpoints')
LOG_DIR    = os.path.expanduser('~/FCV_PROJECT/results')
os.makedirs(LOG_DIR, exist_ok=True)

# ── Config ─────────────────────────────────────────────────────────────
BATCH_SIZE  = 8
NUM_WORKERS = 2
CLIP_LEN    = 16
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODES       = ['rgb', 'person_only', 'bg_only']

# ── Parse args ─────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--ckpt', type=str, default='baseline_best.pth',
                    help='Checkpoint filename inside checkpoints/ (e.g. debiased_best.pth)')
args, _ = parser.parse_known_args()

CKPT_PATH   = os.path.join(CKPT_DIR, args.ckpt)
# baseline_best.pth -> "baseline" | debiased_best.pth -> "debiased"
CKPT_PREFIX = args.ckpt.replace('.pth', '').replace('_best', '').replace('_latest', '')


def load_class_names():
    idx_to_class = {}
    with open(os.path.join(SPLIT_ROOT, 'classInd.txt'), 'r') as f:
        for line in f:
            idx, name = line.strip().split()
            idx_to_class[int(idx) - 1] = name
    return idx_to_class


def load_model_from_ckpt():
    model    = get_model(num_classes=101, pretrained=False).to(DEVICE)
    ckpt     = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    best_acc = ckpt.get('best_acc', '?')
    if isinstance(best_acc, float):
        print(f"  Loaded checkpoint (val_acc={best_acc:.4f})")
    else:
        print(f"  Loaded checkpoint")
    return model


def evaluate(model, loader, desc='eval'):
    correct_total = 0
    total_total   = 0
    per_class     = defaultdict(lambda: {'correct': 0, 'total': 0})

    with torch.no_grad():
        for clips, labels in tqdm(loader, desc=desc, leave=False):
            clips, labels = clips.to(DEVICE), labels.to(DEVICE)
            outputs = model(clips)
            preds   = outputs.argmax(dim=1)
            for pred, label in zip(preds, labels):
                l = label.item()
                per_class[l]['total']   += 1
                per_class[l]['correct'] += int(pred.item() == l)
            correct_total += (preds == labels).sum().item()
            total_total   += labels.size(0)

    overall_acc = correct_total / total_total if total_total > 0 else 0.0
    return overall_acc, per_class


def make_loader(mode):
    dataset = UCF101Dataset(
        root_dir=DATA_ROOT,
        split_file=os.path.join(SPLIT_ROOT, 'testlist01.txt'),
        class_index_file=os.path.join(SPLIT_ROOT, 'classInd.txt'),
        clip_len=CLIP_LEN,
        transform=get_transforms('test'),
        mode=mode,
    )
    return DataLoader(dataset, batch_size=BATCH_SIZE,
                      shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)


def main():
    print(f"\n{'='*58}")
    print(f"  Scene Bias Diagnostics — {CKPT_PREFIX.upper()}")
    print(f"{'='*58}")
    print(f"  Device     : {DEVICE}")
    print(f"  Checkpoint : {CKPT_PATH}")
    print(f"  Output tag : {CKPT_PREFIX}_*.csv / {CKPT_PREFIX}_summary.txt")
    print(f"  Modes      : {MODES}\n")

    model        = load_model_from_ckpt()
    idx_to_class = load_class_names()
    results      = {}

    for mode in MODES:
        print(f"\n-- Evaluating [{mode}] --")
        loader = make_loader(mode)
        acc, per_class = evaluate(model, loader, desc=f'  {mode}')
        results[mode] = (acc, per_class)
        print(f"  [{mode}] Top-1 accuracy: {acc*100:.2f}%")

    # ── Summary ────────────────────────────────────────────────────────
    rgb_acc    = results['rgb'][0]
    person_acc = results['person_only'][0]
    bg_acc     = results['bg_only'][0]
    bias_score = bg_acc / (rgb_acc + 1e-8)

    interp = ('HIGH scene bias detected' if bias_score > 0.4 else
              'Moderate scene bias'       if bias_score > 0.2 else
              'Low scene bias')

    summary = (
        f"\n{'='*58}\n"
        f"  SCENE BIAS RESULTS — {CKPT_PREFIX.upper()}\n"
        f"{'='*58}\n"
        f"  Normal  (rgb)         : {rgb_acc*100:6.2f}%\n"
        f"  Person-only           : {person_acc*100:6.2f}%\n"
        f"  Background-only       : {bg_acc*100:6.2f}%\n"
        f"{'-'*58}\n"
        f"  Robustness gap        : {(rgb_acc-person_acc)*100:6.2f}%\n"
        f"    (normal - person_only; lower = more robust)\n\n"
        f"  Background bias score : {bias_score*100:6.2f}%\n"
        f"    (bg_only / normal; higher = more scene-biased)\n\n"
        f"  Interpretation: {interp}\n"
        f"{'='*58}\n"
    )
    print(summary)

    # ── Save outputs — all prefixed with checkpoint name ───────────────
    summary_path  = os.path.join(LOG_DIR, f'{CKPT_PREFIX}_summary.txt')
    perclass_path = os.path.join(LOG_DIR, f'{CKPT_PREFIX}_perclass.csv')
    bias_path     = os.path.join(LOG_DIR, f'{CKPT_PREFIX}_bias.csv')

    with open(summary_path, 'w') as f:
        f.write(summary)
    print(f"  Summary saved    -> {summary_path}")

    # per-class CSV
    all_labels = sorted(idx_to_class.keys())

    def acc_for(mode, l):
        pc = results[mode][1]
        if pc[l]['total'] == 0:
            return 0.0
        return pc[l]['correct'] / pc[l]['total']

    with open(perclass_path, 'w') as f:
        f.write('class_idx,class_name,rgb_acc,person_only_acc,bg_only_acc\n')
        for l in all_labels:
            f.write(f"{l},{idx_to_class[l]},"
                    f"{acc_for('rgb',l):.4f},"
                    f"{acc_for('person_only',l):.4f},"
                    f"{acc_for('bg_only',l):.4f}\n")
    print(f"  Per-class saved  -> {perclass_path}")

    # bias ranking CSV
    rows = []
    for l in all_labels:
        r  = acc_for('rgb', l)
        p  = acc_for('person_only', l)
        bg = acc_for('bg_only', l)
        rows.append((idx_to_class[l], r, bg, p,
                     bg / (r + 1e-8),   # bias score
                     r - p))            # robustness gap

    rows.sort(key=lambda x: x[4], reverse=True)

    with open(bias_path, 'w') as f:
        f.write('class_name,rgb_acc,bg_only_acc,person_only_acc,bias_score,robustness_gap\n')
        for row in rows:
            f.write(f"{row[0]},{row[1]:.4f},{row[2]:.4f},{row[3]:.4f},"
                    f"{row[4]:.4f},{row[5]:.4f}\n")
    print(f"  Bias CSV saved   -> {bias_path}")

    # top 10
    print(f"\n  Top 10 most scene-biased classes:")
    print(f"  {'Class':<28} {'Normal':>8} {'BG-only':>8} {'Person':>8} {'Bias':>8}")
    print(f"  {'-'*60}")
    for row in rows[:10]:
        print(f"  {row[0]:<28} {row[1]*100:7.1f}% {row[2]*100:7.1f}%"
              f" {row[3]*100:7.1f}% {row[4]*100:7.1f}%")

    print(f"\n  Done. All results saved to {LOG_DIR}/\n")


if __name__ == '__main__':
    main()