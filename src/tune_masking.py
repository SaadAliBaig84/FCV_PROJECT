"""
tune_masking.py — Visually compare threshold and model settings

Shows a grid of person_only results at different thresholds
so you can pick the best one before re-running precompute_masks.py.

Usage:
  python src/tune_masking.py                        # random video
  python src/tune_masking.py --class Kayaking
  python src/tune_masking.py --class Diving --model deeplab_resnet
  python src/tune_masking.py --class SoccerPenalty --model segformer

Output:
  results/threshold_tuning_<class>_<model>.jpg
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import random
import numpy as np
import cv2
import importlib

DATA_ROOT = os.path.expanduser('~/FCV_PROJECT/data/UCF101/UCF-101')
LOG_DIR   = os.path.expanduser('~/FCV_PROJECT/results')
os.makedirs(LOG_DIR, exist_ok=True)

THRESHOLDS  = [0.3, 0.5, 0.7, 0.85]
FRAME_W     = 280
FRAME_H     = 200
LABEL_H     = 32
HEADER_H    = 50

parser = argparse.ArgumentParser()
parser.add_argument('--class',  dest='class_name', default=None)
parser.add_argument('--model',  dest='model',
                    default='deeplab_resnet',
                    choices=['deeplab_mobile', 'deeplab_resnet', 'segformer'])
parser.add_argument('--video',  dest='video_name', default=None)
args = parser.parse_args()


def pick_video(class_name):
    if class_name is None:
        class_name = random.choice(os.listdir(DATA_ROOT))
    class_dir = os.path.join(DATA_ROOT, class_name)
    videos    = [v for v in os.listdir(class_dir) if v.endswith('.avi')]
    return class_name, os.path.join(class_dir, random.choice(videos))


def load_frame(video_path, frame_idx=8):
    """Load a single representative frame from video."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(frame_idx, total - 1))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return np.zeros((240, 320, 3), dtype=np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def add_label(img, text, color=(255, 255, 255)):
    out = np.zeros((LABEL_H, img.shape[1], 3), dtype=np.uint8)
    out[:] = (30, 30, 30)
    cv2.putText(out, text, (6, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return np.vstack([out, img])


def main():
    # Override model in masking module before import
    import src.masking as masking_mod
    masking_mod.MODEL_CHOICE = args.model
    masking_mod._model = None   # reset cached model
    masking_mod._processor = None

    from src.masking import get_mask_with_prob, apply_person_only, apply_bg_only

    class_name, video_path = pick_video(args.class_name)
    video_name = os.path.basename(video_path)
    print(f"\nClass : {class_name}")
    print(f"Video : {video_name}")
    print(f"Model : {args.model}")
    print(f"Testing thresholds: {THRESHOLDS}\n")

    # Load a few frames to test
    frame_indices = [4, 8, 12]
    frames = []
    for fi in frame_indices:
        frames.append(load_frame(video_path, fi))

    # Build grid:
    # Rows = thresholds
    # Cols = original | person_only | bg_only  (for each frame)
    n_cols   = len(frames) * 3
    total_w  = n_cols * FRAME_W
    total_h  = HEADER_H + len(THRESHOLDS) * (FRAME_H + LABEL_H)
    grid     = np.full((total_h, total_w, 3), 20, dtype=np.uint8)

    # Header
    header_text = f"{class_name}  /  {video_name}  /  model={args.model}"
    cv2.putText(grid, header_text, (10, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1, cv2.LINE_AA)

    for row_i, thresh in enumerate(THRESHOLDS):
        print(f"  Processing threshold={thresh}...", end='', flush=True)
        y_start = HEADER_H + row_i * (FRAME_H + LABEL_H)

        col_i = 0
        for frame in frames:
            mask, prob = get_mask_with_prob(frame, threshold=thresh)
            person     = apply_person_only(frame, mask)
            bg         = apply_bg_only(frame, mask)

            # Grey pixels as % of frame
            grey_pct = (mask == 0).mean() * 100

            for variant, label, color in [
                (frame,  f't={thresh} | orig',            (180, 180, 180)),
                (person, f'person_only | bg={grey_pct:.0f}%', (100, 220, 100)),
                (bg,     f'bg_only',                      (100, 160, 255)),
            ]:
                cell     = cv2.resize(variant, (FRAME_W, FRAME_H))
                cell_bgr = cv2.cvtColor(cell, cv2.COLOR_RGB2BGR)
                labeled  = add_label(cell_bgr, label, color)

                x_start = col_i * FRAME_W
                grid[y_start:y_start + FRAME_H + LABEL_H,
                     x_start:x_start + FRAME_W] = labeled
                col_i += 1

        print(" done")

    # Horizontal dividers between threshold rows
    for row_i in range(1, len(THRESHOLDS)):
        y = HEADER_H + row_i * (FRAME_H + LABEL_H)
        cv2.line(grid, (0, y), (total_w, y), (60, 60, 60), 2)

    out_path = os.path.join(LOG_DIR,
        f'threshold_tuning_{class_name}_{args.model}.jpg')
    cv2.imwrite(out_path, grid)
    print(f"\n✓ Saved → {out_path}")
    print(f"\nLook for the threshold where:")
    print(f"  person_only = person clearly visible, background mostly grey")
    print(f"  bg_only     = background visible, person clearly grey")
    print(f"\nThen set THRESHOLD = <best value> in src/masking.py\n")

    try:
        cv2.imshow(f'Threshold Tuning — {class_name}', grid)
        print("Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception:
        pass


if __name__ == '__main__':
    main()