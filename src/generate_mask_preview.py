"""
generate_mask_preview.py — Generate a clean masked preview for report figures

Generates a side-by-side comparison of RGB, person-only, and bg-only
for a specific video using the current masking model (DeepLabV3-MobileNet).

Usage:
  python src/generate_mask_preview.py --class Archery --video v_Archery_g02_c07
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import cv2

DATA_ROOT   = os.path.expanduser('~/FCV_PROJECT/data/UCF101/UCF-101')
MASKED_ROOT = os.path.expanduser('~/FCV_PROJECT/data/UCF101_masked')
LOG_DIR     = os.path.expanduser('~/FCV_PROJECT/results')
os.makedirs(LOG_DIR, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument('--class',  dest='class_name', required=True)
parser.add_argument('--video',  dest='video_name', required=True)
parser.add_argument('--frames', type=int, default=5)
args = parser.parse_args()

CELL_W   = 260
CELL_H   = 195
LABEL_H  = 28
HEADER_H = 44


def load_raw(n=args.frames):
    path = os.path.join(DATA_ROOT, args.class_name, f'{args.video_name}.avi')
    cap  = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs  = np.linspace(0, max(total-1, 0), n, dtype=int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret or frame is None:
            frame = np.zeros((240,320,3), dtype=np.uint8)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def load_npy(mode, n=args.frames):
    path = os.path.join(MASKED_ROOT, mode, args.class_name, f'{args.video_name}.npy')
    if not os.path.exists(path):
        print(f"  .npy not found: {path}")
        print(f"  Run: python src/precompute_masks.py --split both")
        sys.exit(1)
    arr  = np.load(path)
    idxs = np.linspace(0, arr.shape[0]-1, n, dtype=int)
    return [arr[i] for i in idxs]


def make_row(frames, label, color):
    cells = []
    # Label cell
    lc = np.full((CELL_H + LABEL_H, 110, 3), 22, dtype=np.uint8)
    cv2.putText(lc, label.split()[0], (8, LABEL_H + 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    if ' ' in label:
        cv2.putText(lc, label.split()[1], (8, LABEL_H + 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    cells.append(lc)

    for fi, frame in enumerate(frames):
        cell = cv2.resize(frame, (CELL_W, CELL_H))
        bgr  = cv2.cvtColor(cell, cv2.COLOR_RGB2BGR)
        # Label strip at top
        strip = np.full((LABEL_H, CELL_W, 3), 22, dtype=np.uint8)
        cv2.putText(strip, f'frame {fi+1}', (8, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140,140,140), 1, cv2.LINE_AA)
        combined = np.vstack([strip, bgr])
        cells.append(combined)

    return np.hstack(cells)


def main():
    print(f"\nGenerating mask preview...")
    print(f"  Class : {args.class_name}")
    print(f"  Video : {args.video_name}")
    print(f"  Model : DeepLabV3-MobileNetV3 (precomputed .npy)\n")

    rgb    = load_raw()
    person = load_npy('person_only')
    bg     = load_npy('bg_only')

    row_rgb    = make_row(rgb,    'Original RGB',    (255, 255, 255))
    row_person = make_row(person, 'Person Only',     (100, 220, 120))
    row_bg     = make_row(bg,     'Background Only', (100, 160, 255))

    div = np.full((2, row_rgb.shape[1], 3), 55, dtype=np.uint8)

    # Header
    total_w = row_rgb.shape[1]
    header  = np.full((HEADER_H, total_w, 3), 15, dtype=np.uint8)
    title   = f"{args.class_name}  /  {args.video_name}  /  DeepLabV3-MobileNetV3"
    cv2.putText(header, title, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (210, 210, 210), 1, cv2.LINE_AA)

    grid = np.vstack([header, div, row_rgb, div, row_person, div, row_bg])

    out = os.path.join(LOG_DIR, f'report_mask_{args.class_name}_{args.video_name}.jpg')
    cv2.imwrite(out, grid, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"  Saved → {out}")

    try:
        cv2.imshow('Mask Preview', grid)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception:
        pass


if __name__ == '__main__':
    main()