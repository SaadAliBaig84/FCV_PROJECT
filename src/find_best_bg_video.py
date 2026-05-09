"""
find_best_bg_video.py — Find videos where background is most distinctly separated

Scans precomputed bg_only .npy files and finds videos where the
person mask covers the LEAST area — meaning the background is most
visible and distinct from the person.

A low grey% in bg_only means:
  - The person was clearly segmented
  - Most of the frame IS background
  - This is the best video to demonstrate scene bias

Usage:
  python src/find_best_bg_video.py
  python src/find_best_bg_video.py --class Diving
  python src/find_best_bg_video.py --top 20
  python src/find_best_bg_video.py --split test   # only look at test videos
"""

import os
import sys
import argparse
import numpy as np
from tqdm import tqdm

MASKED_ROOT = os.path.expanduser('~/FCV_PROJECT/data/UCF101_masked')
DATA_ROOT   = os.path.expanduser('~/FCV_PROJECT/data/UCF101/UCF-101')
SPLIT_ROOT  = os.path.expanduser(
    '~/FCV_PROJECT/data/UCF101TrainTestSplits-RecognitionTask/ucfTrainTestlist')
LOG_DIR     = os.path.expanduser('~/FCV_PROJECT/results')
os.makedirs(LOG_DIR, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument('--class', dest='class_name', default=None,
                    help='Filter to a specific class')
parser.add_argument('--top',   type=int, default=10,
                    help='How many top videos to show')
parser.add_argument('--split', default='both',
                    choices=['train', 'test', 'both'],
                    help='Which split to search')
parser.add_argument('--save-preview', action='store_true',
                    help='Save a preview image of the top video')
args = parser.parse_args()


def get_video_list(split):
    """Get list of (class_name, video_name) from split file."""
    fname = {
        'train': 'trainlist01.txt',
        'test':  'testlist01.txt',
    }
    videos = []
    for sp in (['train', 'test'] if split == 'both' else [split]):
        with open(os.path.join(SPLIT_ROOT, fname[sp]), 'r') as f:
            for line in f:
                rel_path   = line.strip().split()[0]
                class_name = rel_path.split('/')[0]
                video_name = os.path.splitext(os.path.basename(rel_path))[0]
                videos.append((class_name, video_name, sp))
    return videos


def score_video(class_name, video_name):
    """
    Returns a score dict or None if .npy not found.

    Metrics:
      bg_visible_pct  : % of bg_only frame that is NOT grey (= visible background)
                        HIGHER = better (more background visible, less person area)
      person_grey_pct : % of person_only frame that IS grey (= background suppressed)
                        HIGHER = better (cleaner person extraction)
      combined_score  : average of both — higher = better segmentation quality
    """
    bg_path     = os.path.join(MASKED_ROOT, 'bg_only',
                               class_name, f'{video_name}.npy')
    person_path = os.path.join(MASKED_ROOT, 'person_only',
                               class_name, f'{video_name}.npy')

    if not os.path.exists(bg_path) or not os.path.exists(person_path):
        return None

    bg_arr     = np.load(bg_path).astype(np.float32)
    person_arr = np.load(person_path).astype(np.float32)

    total_px = bg_arr.size

    # In bg_only: grey (128) = where person was removed
    # We want LESS grey = more background visible
    grey_in_bg   = np.sum(np.all(bg_arr == 128, axis=-1))  # grey pixels (all channels=128)
    bg_visible   = 1.0 - (grey_in_bg * 3 / total_px)       # fraction that is real background

    # In person_only: grey (128) = where background was removed
    # We want MORE grey = background well suppressed
    grey_in_person = np.sum(np.all(person_arr == 128, axis=-1))
    person_clean   = (grey_in_person * 3 / total_px)        # fraction that is grey bg

    combined = (bg_visible + person_clean) / 2.0

    return {
        'bg_visible_pct':  round(bg_visible  * 100, 2),
        'person_grey_pct': round(person_clean * 100, 2),
        'combined_score':  round(combined     * 100, 2),
    }


def main():
    print(f"\n{'='*60}")
    print(f"  Finding best background-separated videos")
    print(f"{'='*60}")
    print(f"  Masked root : {MASKED_ROOT}")
    print(f"  Filter class: {args.class_name or 'all'}")
    print(f"  Split       : {args.split}")
    print(f"  Top N       : {args.top}")
    print(f"{'='*60}\n")

    videos = get_video_list(args.split)

    if args.class_name:
        videos = [(c, v, s) for c, v, s in videos
                  if c.lower() == args.class_name.lower()]
        if not videos:
            print(f"Class '{args.class_name}' not found.")
            sys.exit(1)

    print(f"Scanning {len(videos)} videos...\n")

    results = []
    errors  = 0

    for class_name, video_name, split in tqdm(videos, desc='Scoring'):
        score = score_video(class_name, video_name)
        if score is None:
            errors += 1
            continue
        results.append({
            'class':      class_name,
            'video':      video_name,
            'split':      split,
            'video_path': os.path.join(DATA_ROOT, class_name,
                                       f'{video_name}.avi'),
            **score
        })

    if not results:
        print("No scored videos found. Run precompute_masks.py first.")
        sys.exit(1)

    # Sort by combined score descending
    results.sort(key=lambda x: x['combined_score'], reverse=True)

    print(f"\n{'='*60}")
    print(f"  TOP {args.top} VIDEOS — Best Background Separation")
    print(f"{'='*60}")
    print(f"  {'Rank':<5} {'Class':<25} {'BG Visible':>11} {'Person Clean':>13} {'Score':>7}  Video")
    print(f"  {'-'*90}")

    for i, r in enumerate(results[:args.top], 1):
        print(f"  {i:<5} {r['class']:<25} "
              f"{r['bg_visible_pct']:>10.1f}% "
              f"{r['person_grey_pct']:>12.1f}% "
              f"{r['combined_score']:>6.1f}%  "
              f"{r['video']}")

    # Best video summary
    best = results[0]
    print(f"\n{'='*60}")
    print(f"  BEST VIDEO FOR DEMO:")
    print(f"  Class  : {best['class']}")
    print(f"  Video  : {best['video']}")
    print(f"  Path   : {best['video_path']}")
    print(f"  Score  : {best['combined_score']:.1f}%")
    print(f"    BG visible in bg_only    : {best['bg_visible_pct']:.1f}%")
    print(f"    BG suppressed in person  : {best['person_grey_pct']:.1f}%")
    print(f"{'='*60}")

    # Save CSV
    csv_path = os.path.join(LOG_DIR, 'bg_separation_scores.csv')
    with open(csv_path, 'w') as f:
        f.write('rank,class,video,split,bg_visible_pct,person_grey_pct,combined_score,video_path\n')
        for i, r in enumerate(results, 1):
            f.write(f"{i},{r['class']},{r['video']},{r['split']},"
                    f"{r['bg_visible_pct']},{r['person_grey_pct']},"
                    f"{r['combined_score']},{r['video_path']}\n")
    print(f"\n  Full rankings saved → {csv_path}")

    # Save preview of best video
    if args.save_preview:
        import cv2
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from src.visualize_masked_images import build_grid, load_raw_frames, load_npy_frames

        print(f"\n  Saving preview of best video...")
        rgb     = load_raw_frames(best['class'], best['video'])
        person  = load_npy_frames('person_only', best['class'], best['video'])
        bg      = load_npy_frames('bg_only',     best['class'], best['video'])

        if rgb and person and bg:
            grid     = build_grid(rgb, person, bg, best['class'], best['video'])
            out_path = os.path.join(LOG_DIR,
                f"best_bg_preview_{best['class']}_{best['video']}.jpg")
            cv2.imwrite(out_path, grid)
            print(f"  Preview saved → {out_path}")

    print(f"\n  To visualize the best video:")
    print(f"  python src/visualize_npy.py --class {best['class']} "
          f"--video {best['video']}\n")


if __name__ == '__main__':
    main()