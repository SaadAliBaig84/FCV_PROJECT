"""
visualize_masking.py — Visual sanity check for masking

Shows a side-by-side grid of sampled frames in all 3 modes:
  Left   : rgb (original)
  Middle : person_only (grey background)
  Right  : bg_only (grey person)

Usage:
  # Random video from test set
  python src/visualize_masking.py

  # Specific video
  python src/visualize_masking.py /path/to/video.avi

  # Specific class (picks random video from that class)
  python src/visualize_masking.py --class Diving

Output:
  results/masking_preview_<classname>.jpg
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import random
import argparse

from src.masking import process_frame

# ── Config ─────────────────────────────────────────────────────────────
DATA_ROOT  = os.path.expanduser('~/FCV_PROJECT/data/UCF101/UCF-101')
LOG_DIR    = os.path.expanduser('~/FCV_PROJECT/results')
CLIP_LEN   = 4       # how many frames to show side by side (keep small for speed)
FRAME_SIZE = (224, 224)
os.makedirs(LOG_DIR, exist_ok=True)

# Colors for mode labels
LABEL_COLORS = {
    'rgb':         (255, 255, 255),
    'person_only': (100, 220, 120),   # green
    'bg_only':     (100, 160, 255),   # blue
}

MODES = ['rgb', 'person_only', 'bg_only']
MODE_LABELS = {
    'rgb':         'RGB (Original)',
    'person_only': 'Person Only',
    'bg_only':     'Background Only',
}


def pick_video(class_name=None):
    """Pick a random video, optionally from a specific class."""
    if class_name:
        class_dir = os.path.join(DATA_ROOT, class_name)
        if not os.path.exists(class_dir):
            # Case-insensitive search
            all_classes = os.listdir(DATA_ROOT)
            matches = [c for c in all_classes if c.lower() == class_name.lower()]
            if not matches:
                print(f"Class '{class_name}' not found. Available classes:")
                print(', '.join(sorted(all_classes)))
                sys.exit(1)
            class_name = matches[0]
            class_dir  = os.path.join(DATA_ROOT, class_name)
        videos = [v for v in os.listdir(class_dir) if v.endswith('.avi')]
        video_path = os.path.join(class_dir, random.choice(videos))
    else:
        all_classes = os.listdir(DATA_ROOT)
        class_name  = random.choice(all_classes)
        class_dir   = os.path.join(DATA_ROOT, class_name)
        videos      = [v for v in os.listdir(class_dir) if v.endswith('.avi')]
        video_path  = os.path.join(class_dir, random.choice(videos))

    return video_path, class_name


def load_frames(video_path, n_frames=CLIP_LEN):
    """Sample n_frames uniformly from video."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, max(total - 1, 0), n_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    return frames


def add_label(image, text, color):
    """Add a mode label banner at the top of an image."""
    labeled = image.copy()
    cv2.rectangle(labeled, (0, 0), (image.shape[1], 36), (20, 20, 20), -1)
    cv2.putText(labeled, text, (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    return labeled


def add_frame_number(image, frame_num):
    """Add small frame number at bottom right."""
    h, w = image.shape[:2]
    cv2.putText(image, f'frame {frame_num}', (w - 90, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    return image


def build_grid(frames_by_mode, class_name, video_name):
    """
    Build a grid image:
      Rows    = modes (rgb, person_only, bg_only)
      Columns = sampled frames
    """
    n_frames = len(frames_by_mode['rgb'])
    cell_h, cell_w = FRAME_SIZE

    # Header height + rows
    header_h = 50
    grid_h   = header_h + len(MODES) * cell_h
    grid_w   = n_frames * cell_w
    grid     = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
    grid[:]  = (30, 30, 30)

    # Header text
    header_text = f"Class: {class_name}   |   {video_name}"
    cv2.putText(grid, header_text, (10, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2, cv2.LINE_AA)

    for row_idx, mode in enumerate(MODES):
        y_start = header_h + row_idx * cell_h
        frames  = frames_by_mode[mode]

        for col_idx, frame in enumerate(frames):
            x_start = col_idx * cell_w

            # Resize frame to cell size
            cell = cv2.resize(frame, (cell_w, cell_h))

            # Add mode label only on first column
            if col_idx == 0:
                cell = add_label(cell, MODE_LABELS[mode], LABEL_COLORS[mode])

            # Add frame number
            cell = add_frame_number(cell, col_idx + 1)

            # Convert RGB → BGR for OpenCV writing
            cell_bgr = cv2.cvtColor(cell, cv2.COLOR_RGB2BGR)
            grid[y_start:y_start + cell_h, x_start:x_start + cell_w] = cell_bgr

    # Draw grid lines
    for col in range(1, n_frames):
        x = col * cell_w
        cv2.line(grid, (x, header_h), (x, grid_h), (60, 60, 60), 1)
    for row in range(1, len(MODES)):
        y = header_h + row * cell_h
        cv2.line(grid, (0, y), (grid_w, y), (60, 60, 60), 2)

    return grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('video', nargs='?', default=None,
                        help='Path to a specific video file')
    parser.add_argument('--class', dest='class_name', default=None,
                        help='UCF-101 class name to sample from (e.g. Diving)')
    args = parser.parse_args()

    # ── Pick video ─────────────────────────────────────────────────────
    if args.video:
        video_path = args.video
        class_name = os.path.basename(os.path.dirname(video_path))
    else:
        video_path, class_name = pick_video(args.class_name)

    video_name = os.path.basename(video_path)
    print(f"\nVideo : {video_path}")
    print(f"Class : {class_name}")
    print(f"Sampling {CLIP_LEN} frames...\n")

    # ── Load raw frames ────────────────────────────────────────────────
    raw_frames = load_frames(video_path, CLIP_LEN)
    print(f"Loaded {len(raw_frames)} frames. Applying masks...\n")

    # ── Apply each mode ────────────────────────────────────────────────
    frames_by_mode = {}
    for mode in MODES:
        print(f"  Processing [{mode}]...", end='', flush=True)
        processed = []
        for frame in raw_frames:
            try:
                processed.append(process_frame(frame, mode))
            except Exception as e:
                print(f"\n    Warning: masking failed ({e}), using original frame")
                processed.append(frame)
        frames_by_mode[mode] = processed
        print(" done")

    # ── Build and save grid ────────────────────────────────────────────
    print(f"\nBuilding grid...")
    grid = build_grid(frames_by_mode, class_name, video_name)

    safe_name = class_name.replace('/', '_')
    out_path  = os.path.join(LOG_DIR, f'masking_preview_{safe_name}.jpg')
    cv2.imwrite(out_path, grid)

    print(f"\n✓ Saved → {out_path}")
    print(f"\nGrid layout:")
    print(f"  Row 1 (white label)  = RGB Original")
    print(f"  Row 2 (green label)  = Person Only  — background is grey")
    print(f"  Row 3 (blue label)   = BG Only      — person is grey\n")

    # Also show interactively if display is available
    try:
        cv2.imshow(f'Masking Preview — {class_name}', grid)
        print("Press any key to close the preview window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception:
        print("(No display available — check the saved jpg)")


if __name__ == '__main__':
    main()