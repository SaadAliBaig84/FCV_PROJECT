import os
import sys

import torch
import cv2
import numpy as np
from torchvision import transforms

# ── Works whether called as `python src/predict.py` or imported from project root ──
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR) if os.path.basename(_SRC_DIR) == 'src' else _SRC_DIR
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.model import get_model  # works from project root
# fallback if this file lives inside src/ itself:
try:
    from src.model import get_model
except ModuleNotFoundError:
    from model import get_model

# ── Paths ──────────────────────────────────────────────────────────────
CKPT_PATH  = os.path.expanduser('~/FCV_PROJECT/checkpoints/baseline_best.pth')
CLASS_FILE = os.path.expanduser(
    '~/FCV_PROJECT/data/UCF101TrainTestSplits-RecognitionTask/ucfTrainTestlist/classInd.txt')

DEVICE   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CLIP_LEN = 16

# ── Module-level cache (loaded once, reused by Flask) ──────────────────
_model       = None
_idx_to_class = None


def load_class_names():
    """Load and cache class index mapping."""
    global _idx_to_class
    if _idx_to_class is None:
        _idx_to_class = {}
        with open(CLASS_FILE, 'r') as f:
            for line in f:
                idx, name = line.strip().split()
                _idx_to_class[int(idx) - 1] = name
    return _idx_to_class


def load_model():
    """Load and cache the model (safe to call multiple times)."""
    global _model
    if _model is None:
        _model = get_model(num_classes=101, pretrained=False).to(DEVICE)
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
        _model.load_state_dict(ckpt['model_state_dict'])
        _model.eval()
        print(f"Loaded model (trained to val_acc={ckpt['best_acc']:.4f})")
    return _model


def preprocess_video(video_path):
    """Sample CLIP_LEN frames uniformly and return a (1, C, T, H, W) tensor."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, max(total_frames - 1, 0), CLIP_LEN, dtype=int)

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((128, 171)),
        transforms.CenterCrop((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(transform(frame))
    cap.release()

    clip = torch.stack(frames, dim=0)       # (T, C, H, W)
    clip = clip.permute(1, 0, 2, 3)         # (C, T, H, W)
    clip = clip.unsqueeze(0).to(DEVICE)     # (1, C, T, H, W)
    return clip


def predict(video_path, top_k=5):
    """
    Run inference on a video file.

    Returns a list of dicts:
        [{'class': str, 'confidence': float (0–100), 'index': int}, ...]
    Also prints results to stdout (CLI usage).
    """
    idx_to_class = load_class_names()
    model        = load_model()

    print(f"\nVideo: {video_path}")
    clip = preprocess_video(video_path)

    with torch.no_grad():
        outputs = model(clip)
        probs   = torch.softmax(outputs, dim=1)[0]

    top_probs, top_indices = torch.topk(probs, top_k)

    results = []
    print(f"\nTop {top_k} predictions:")
    print(f"{'Rank':<6} {'Class':<30} {'Confidence'}")
    print("-" * 50)
    for rank, (prob, idx) in enumerate(zip(top_probs, top_indices), 1):
        class_name = idx_to_class[idx.item()]
        confidence = prob.item() * 100
        bar = '█' * int(prob.item() * 40)
        print(f"  {rank}.  {class_name:<28} {confidence:5.1f}%  {bar}")
        results.append({
            'class':      class_name,
            'confidence': round(confidence, 2),
            'index':      idx.item(),
        })

    print(f"\n→ Predicted: {results[0]['class']} ({results[0]['confidence']:.1f}% confident)")
    return results


# ── CLI entry point ────────────────────────────────────────────────────
if __name__ == '__main__':
    if len(sys.argv) < 2:
        import random
        test_root = os.path.expanduser('~/FCV_PROJECT/data/UCF101/UCF-101')
        classes   = os.listdir(test_root)
        rand_class = random.choice(classes)
        videos     = os.listdir(os.path.join(test_root, rand_class))
        rand_video = random.choice(videos)
        video_path = os.path.join(test_root, rand_class, rand_video)
        print(f"No video specified — picking random: {rand_class}/{rand_video}")
        print(f"Ground truth class: {rand_class}")
    else:
        video_path = sys.argv[1]

    predict(video_path)