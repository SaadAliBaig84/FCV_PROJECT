import os
import sys
import tempfile

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR      = os.path.join(PROJECT_ROOT, 'src')
for p in (PROJECT_ROOT, SRC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import cv2
import numpy as np
from torchvision import transforms
from src.model import get_model

app = Flask(__name__, static_folder='static')
CORS(app)

# ── Paths ──────────────────────────────────────────────────────────────
CKPT_DIR   = os.path.expanduser('~/FCV_PROJECT/checkpoints')
CLASS_FILE = os.path.expanduser(
    '~/FCV_PROJECT/data/UCF101TrainTestSplits-RecognitionTask/ucfTrainTestlist/classInd.txt')
BASELINE_CKPT  = os.path.join(CKPT_DIR, 'baseline_best.pth')
DEBIASED_CKPT  = os.path.join(CKPT_DIR, 'debiased_best.pth')
EXTENDED_CKPT  = os.path.join(CKPT_DIR, 'baseline_extended_best.pth')

DEVICE   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CLIP_LEN = 16

# ── Cached models ──────────────────────────────────────────────────────
_models       = {}
_idx_to_class = None


def load_class_names():
    global _idx_to_class
    if _idx_to_class is None:
        _idx_to_class = {}
        with open(CLASS_FILE, 'r') as f:
            for line in f:
                idx, name = line.strip().split()
                _idx_to_class[int(idx) - 1] = name
    return _idx_to_class


def load_model(model_key):
    if model_key not in _models:
        ckpt_path = BASELINE_CKPT if model_key == 'baseline' else EXTENDED_CKPT if model_key == 'extended' else DEBIASED_CKPT
        model = get_model(num_classes=101, pretrained=False).to(DEVICE)
        ckpt  = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        _models[model_key] = (model, ckpt.get('best_acc', 0.0))
        print(f"[app] Loaded {model_key} model (val_acc={_models[model_key][1]:.4f})")
    return _models[model_key][0]


def preprocess_video(video_path):
    cap    = cv2.VideoCapture(video_path)
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, max(total - 1, 0), CLIP_LEN, dtype=int)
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
    clip = torch.stack(frames, dim=0).permute(1, 0, 2, 3).unsqueeze(0).to(DEVICE)
    return clip


# ── Routes ─────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/api/status', methods=['GET'])
def status():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return jsonify({
        'device':              str(DEVICE),
        'gpu':                 gpu,
        'checkpoint_baseline': os.path.exists(BASELINE_CKPT),
        'checkpoint_debiased': os.path.exists(DEBIASED_CKPT),
        'checkpoint_extended': os.path.exists(EXTENDED_CKPT),
        'class_file':          os.path.exists(CLASS_FILE),
    })


@app.route('/api/thumbnail', methods=['POST'])
def thumbnail():
    """Extract a middle frame from uploaded video and return as base64 JPEG."""
    if 'video' not in request.files:
        return jsonify({'error': 'No video'}), 400
    video_file = request.files['video']
    suffix = os.path.splitext(video_file.filename)[1] or '.avi'
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        video_file.save(tmp.name)
        tmp_path = tmp.name
    try:
        cap   = cv2.VideoCapture(tmp_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(total // 2, 0))
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            return jsonify({'error': 'Could not read frame'}), 500
        h, w  = frame.shape[:2]
        scale = min(640/w, 360/h)
        frame = cv2.resize(frame, (int(w*scale), int(h*scale)))
        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        import base64
        b64 = base64.b64encode(buf).decode('utf-8')
        return jsonify({'thumbnail': f'data:image/jpeg;base64,{b64}'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        os.unlink(tmp_path)


@app.route('/api/predict', methods=['POST'])
def predict():
    if 'video' not in request.files:
        return jsonify({'error': 'No video uploaded'}), 400

    model_key = request.form.get('model', 'baseline')
    if model_key not in ('baseline', 'debiased', 'extended'):
        return jsonify({'error': f'Unknown model: {model_key}'}), 400

    video_file = request.files['video']
    suffix     = os.path.splitext(video_file.filename)[1] or '.avi'

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        video_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        model        = load_model(model_key)
        idx_to_class = load_class_names()
        clip         = preprocess_video(tmp_path)

        with torch.no_grad():
            probs = torch.softmax(model(clip), dim=1)[0]

        top_probs, top_idxs = torch.topk(probs, 5)
        predictions = [
            {'class': idx_to_class[i.item()],
             'confidence': round(p.item() * 100, 2),
             'index': i.item()}
            for p, i in zip(top_probs, top_idxs)
        ]

        return jsonify({
            'predictions':    predictions,
            'device':         str(DEVICE),
            'model':          model_key,
            'top_class':      predictions[0]['class'],
            'top_confidence': predictions[0]['confidence'],
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        os.unlink(tmp_path)


if __name__ == '__main__':
    print(f"Device: {DEVICE}")
    print("Starting server → http://localhost:5000")
    app.run(debug=True, port=5000)