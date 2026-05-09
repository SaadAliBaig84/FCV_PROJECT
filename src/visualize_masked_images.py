"""
visualize_npy.py — Visualize precomputed masked .npy clips

Shows a side-by-side grid comparing:
  Row 1 : Original RGB frames
  Row 2 : person_only masked frames
  Row 3 : bg_only masked frames

Usage:
  # Random class, random video
  python src/visualize_npy.py

  # Specific class
  python src/visualize_npy.py --class Kayaking

  # Specific video name (without extension)
  python src/visualize_npy.py --class Kayaking --video v_Kayaking_g01_c01

Output:
  results/npy_preview_<classname>_<videoname>.jpg
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import random
import numpy as np
import cv2

# ── Paths ──────────────────────────────────────────────────────────────
DATA_ROOT   = os.path.expanduser('~/FCV_PROJECT/data/UCF101/UCF-101')
MASKED_ROOT = os.path.expanduser('~/FCV_PROJECT/data/UCF101_masked')
LOG_DIR     = os.path.expanduser('~/FCV_PROJECT/results')
os.makedirs(LOG_DIR, exist_ok=True)

CELL_W      = 240
CELL_H      = 180
N_FRAMES    = 6    # how many frames to show per row
HEADER_H    = 50
ROW_LABEL_W = 130

# ── Args ───────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--class',  dest='class_name', default=None)
parser.add_argument('--video',  dest='video_name', default=None)
args = parser.parse_args()


def pick_video(class_name=None, video_name=None):
    if class_name is None:
        classes    = os.listdir(os.path.join(MASKED_ROOT, 'person_only'))
        class_name = random.choice(classes)

    class_dir = os.path.join(MASKED_ROOT, 'person_only', class_name)
    if not os.path.exists(class_dir):
        print(f"Class '{class_name}' not found in masked data.")
        sys.exit(1)

    if video_name is None:
        npys       = [f for f in os.listdir(class_dir) if f.endswith('.npy')]
        video_name = random.choice(npys).replace('.npy', '')

    return class_name, video_name


def load_raw_frames(class_name, video_name, n=N_FRAMES):
    # Find the original .avi
    avi_path = os.path.join(DATA_ROOT, class_name, f'{video_name}.avi')
    if not os.path.exists(avi_path):
        return None

    cap   = cv2.VideoCapture(avi_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs  = np.linspace(0, max(total - 1, 0), n, dtype=int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret or frame is None:
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def load_npy_frames(mode, class_name, video_name, n=N_FRAMES):
    npy_path = os.path.join(MASKED_ROOT, mode, class_name, f'{video_name}.npy')
    if not os.path.exists(npy_path):
        print(f"  Missing: {npy_path}")
        return None
    arr    = np.load(npy_path)   # (16, H, W, 3)
    idxs   = np.linspace(0, arr.shape[0] - 1, n, dtype=int)
    return [arr[i] for i in idxs]


def make_row(frames, label, label_color):
    """Build one row: label cell + N frame cells."""
    cells = []

    # Label cell
    label_cell = np.full((CELL_H, ROW_LABEL_W, 3), 30, dtype=np.uint8)
    # Draw label text (word wrap at ~12 chars)
    words = label.split('\n')
    for wi, word in enumerate(words):
        cv2.putText(label_cell, word,
                    (8, 30 + wi * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    label_color, 1, cv2.LINE_AA)
    cells.append(label_cell)

    # Frame cells
    for frame in frames:
        cell = cv2.resize(frame, (CELL_W, CELL_H))
        cell_bgr = cv2.cvtColor(cell, cv2.COLOR_RGB2BGR)
        # Thin border
        cv2.rectangle(cell_bgr, (0, 0),
                      (CELL_W - 1, CELL_H - 1), (60, 60, 60), 1)
        cells.append(cell_bgr)

    return np.hstack(cells)


def build_grid(rgb_frames, person_frames, bg_frames, class_name, video_name):
    total_w = ROW_LABEL_W + N_FRAMES * CELL_W

    # Header
    header = np.full((HEADER_H, total_w, 3), 20, dtype=np.uint8)
    title  = f"{class_name}  /  {video_name}"
    cv2.putText(header, title, (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 220, 220), 2, cv2.LINE_AA)

    # Frame index labels along top
    for i in range(N_FRAMES):
        x = ROW_LABEL_W + i * CELL_W + CELL_W // 2 - 20
        cv2.putText(header, f'frame {i+1}', (x, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 140, 140), 1, cv2.LINE_AA)

    # Rows
    row_rgb    = make_row(rgb_frames,    'Original\nRGB',     (255, 255, 255))
    row_person = make_row(person_frames, 'Person\nOnly',      (100, 220, 100))
    row_bg     = make_row(bg_frames,     'Background\nOnly',  (100, 160, 255))

    # Dividers between rows
    div = np.full((2, total_w, 3), 60, dtype=np.uint8)

    grid = np.vstack([header, div, row_rgb, div, row_person, div, row_bg])
    return grid


def main():
    class_name, video_name = pick_video(args.class_name, args.video_name)
    print(f"\nClass : {class_name}")
    print(f"Video : {video_name}\n")

    # Load frames
    print("Loading original RGB frames...")
    rgb_frames = load_raw_frames(class_name, video_name)
    if rgb_frames is None:
        print("  Original .avi not found — using grey placeholder")
        rgb_frames = [np.full((240, 320, 3), 80, dtype=np.uint8)] * N_FRAMES

    print("Loading person_only .npy...")
    person_frames = load_npy_frames('person_only', class_name, video_name)

    print("Loading bg_only .npy...")
    bg_frames = load_npy_frames('bg_only', class_name, video_name)

    if person_frames is None or bg_frames is None:
        print("\nERROR: .npy files not found. Run precompute_masks.py first.")
        sys.exit(1)

    # Grey pixel stats
    person_arr = np.stack(person_frames)
    bg_arr     = np.stack(bg_frames)
    total_px   = person_arr.size
    grey_in_person = (person_arr == 128).sum()
    grey_in_bg     = (bg_arr     == 128).sum()

    print(f"\nMask quality check:")
    print(f"  person_only — grey (suppressed bg) : "
          f"{grey_in_person/total_px*100:.1f}% of pixels")
    print(f"  bg_only     — grey (suppressed person) : "
          f"{grey_in_bg/total_px*100:.1f}% of pixels")

    # Build and save grid
    print("\nBuilding grid...")
    grid = build_grid(rgb_frames, person_frames, bg_frames,
                      class_name, video_name)

    out_path = os.path.join(LOG_DIR,
        f'npy_preview_{class_name}_{video_name}.jpg')
    cv2.imwrite(out_path, grid)
    print(f"\n✓ Saved → {out_path}")
    print(f"\nGrid layout:")
    print(f"  Row 1 (white)  = Original RGB")
    print(f"  Row 2 (green)  = Person Only  — background is grey (128)")
    print(f"  Row 3 (blue)   = BG Only      — person is grey (128)\n")

    # Try to show interactively
    try:
        cv2.imshow(f'NPY Preview — {class_name}', grid)
        print("Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception:
        print("(No display — check the saved jpg)")


if __name__ == '__main__':
    main()