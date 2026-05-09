"""
precompute_masks.py — GPU-accelerated mask precomputation

Uses DeepLabV3 on RTX 4050 (~1ms/frame) to precompute person_only
and bg_only versions of all videos and save as .npy files.

Estimated time: ~6-10 minutes for both splits combined.

Run:
  python src/precompute_masks.py                    # both modes, both splits
  python src/precompute_masks.py --mode person_only
  python src/precompute_masks.py --split train
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import cv2
from tqdm import tqdm

DATA_ROOT   = os.path.expanduser('~/FCV_PROJECT/data/UCF101/UCF-101')
SPLIT_ROOT  = os.path.expanduser('~/FCV_PROJECT/data/UCF101TrainTestSplits-RecognitionTask/ucfTrainTestlist')
OUTPUT_ROOT = os.path.expanduser('~/FCV_PROJECT/data/UCF101_masked')
CLIP_LEN    = 16

parser = argparse.ArgumentParser()
parser.add_argument('--mode',   default='both',
                    choices=['person_only', 'bg_only', 'both'])
parser.add_argument('--split',  default='both',
                    choices=['train', 'test', 'both'])
args = parser.parse_args()

MODES  = ['person_only', 'bg_only'] if args.mode == 'both' else [args.mode]
SPLITS = ['train', 'test']          if args.split == 'both' else [args.split]


def load_frames(video_path, n=CLIP_LEN):
    cap    = cv2.VideoCapture(video_path)
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs   = np.linspace(0, max(total - 1, 0), n, dtype=int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret or frame is None:
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def get_video_list(split):
    fname = 'trainlist01.txt' if split == 'train' else 'testlist01.txt'
    videos = []
    with open(os.path.join(SPLIT_ROOT, fname), 'r') as f:
        for line in f:
            rel_path   = line.strip().split()[0]
            class_name = rel_path.split('/')[0]
            video_name = os.path.splitext(os.path.basename(rel_path))[0]
            full_path  = os.path.join(DATA_ROOT, rel_path)
            if os.path.exists(full_path):
                videos.append((full_path, class_name, video_name))
    return videos


def precompute(split, mode):
    from src.masking import process_frames_batch

    videos = get_video_list(split)
    out_dir = os.path.join(OUTPUT_ROOT, mode)
    print(f"\n  [{split} / {mode}] {len(videos)} videos → {out_dir}/")

    ok = skip = err = 0

    for video_path, class_name, video_name in tqdm(videos, desc=f'  {mode}'):
        out_path = os.path.join(out_dir, class_name, f'{video_name}.npy')

        if os.path.exists(out_path):
            skip += 1
            continue

        try:
            frames  = load_frames(video_path)
            masked  = process_frames_batch(frames, mode)   # GPU batch call
            arr     = np.stack(masked, axis=0).astype(np.uint8)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            np.save(out_path, arr)
            ok += 1
        except Exception as e:
            err += 1
            print(f"\n  Error on {video_name}: {e}")

    print(f"  Done: {ok} saved, {skip} skipped, {err} errors")


def main():
    print(f"\n{'='*58}")
    print(f"  GPU Mask Precomputation (DeepLabV3 on CUDA)")
    print(f"{'='*58}")
    print(f"  Modes  : {MODES}")
    print(f"  Splits : {SPLITS}")
    print(f"  Output : {OUTPUT_ROOT}")
    print(f"  NOTE: Safe to interrupt and re-run — skips existing files.")
    print(f"{'='*58}\n")

    # warm up GPU and load model once
    print("  Loading model on GPU...")
    from src.masking import get_mask
    import numpy as np
    get_mask(np.zeros((240, 320, 3), dtype=np.uint8))
    print("  Model ready.\n")

    for split in SPLITS:
        for mode in MODES:
            precompute(split, mode)

    print(f"\n  All done. Masked clips → {OUTPUT_ROOT}")
    print(f"  Now run: python train_debiased.py\n")


if __name__ == '__main__':
    main()