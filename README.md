# Beyond Accuracy: Detecting and Mitigating Scene Bias in Video Action Recognition

**CS4059 — Fundamentals of Computer Vision | FAST NUCES Karachi | Spring 2026**  
Arqam Siddiqi (22K-4142) · Saad Ali Baig (22K-4131)

---

## What This Project Does

Standard action recognition models often cheat — they learn to recognise the background scene instead of the human action. A model trained on UCF-101 can identify "Kayaking" just by seeing a river, without ever looking at the paddler.

This project:
1. Trains a baseline R3D-18 model on UCF-101
2. Proves the scene bias exists using person-only and background-only diagnostic tests
3. Trains a debiased model using background suppression augmentation to fix it
4. Provides a web UI to compare all three models (baseline, debiased, control) side by side

---

## Project Structure

```
FCV_PROJECT/
├── app.py                         ← Flask backend (web UI server)
├── train_baseline.py              ← Train the baseline model
├── train_debiased.py              ← Train the debiased model
├── train_baseline_extended.py     ← Train the control experiment model
├── static/
│   └── index.html                 ← Web UI frontend
├── src/
│   ├── dataset.py                 ← UCF-101 dataset loader
│   ├── model.py                   ← R3D-18 model definition
│   ├── predict.py                 ← Single video inference
│   ├── diagnose.py                ← Scene bias diagnostic evaluation
│   ├── masking.py                 ← GPU segmentation (DeepLabV3-MobileNetV3)
│   ├── precompute_masks.py        ← Precompute person/bg masks for all videos
│   ├── visualize_masking.py       ← Visualize masking on a video (live)
│   ├── visualize_npy.py           ← Visualize precomputed .npy mask files
│   ├── find_best_bg_video.py      ← Find videos with cleanest segmentation
│   ├── tune_masking.py            ← Compare segmentation thresholds visually
│   └── generate_mask_preview.py   ← Generate mask figure for report
├── data/
│   ├── UCF101/UCF-101/            ← Video files (download separately)
│   ├── UCF101TrainTestSplits-.../  ← Split files (download separately)
│   └── UCF101_masked/             ← Precomputed .npy masks (generated)
├── checkpoints/
│   ├── baseline_best.pth          ← Best baseline checkpoint
│   ├── debiased_best.pth          ← Best debiased checkpoint
│   └── baseline_extended_best.pth ← Best control checkpoint
└── results/                       ← Diagnostic CSVs, preview images, logs
```

---

## Setup

### 1. Install dependencies

```bash
pip install torch torchvision
pip install flask flask-cors
pip install opencv-python numpy tqdm
pip install rembg onnxruntime
pip install mediapipe
```

### 2. Download UCF-101

Download from: https://www.crcv.ucf.edu/data/UCF101.php

Place videos at:
```
~/FCV_PROJECT/data/UCF101/UCF-101/<ClassName>/<video>.avi
```

Download train/test splits and place at:
```
~/FCV_PROJECT/data/UCF101TrainTestSplits-RecognitionTask/ucfTrainTestlist/
```

---

## Running Inference

### Web UI (recommended)

```bash
cd ~/FCV_PROJECT
python app.py
```

Open `http://localhost:5000` in your browser.

- Upload any `.avi` or `.mp4` video
- Select **Baseline**, **Debiased**, or **Extended (Control)**
- Click **Run All Three** to compare all models side by side
- The comparison callout shows whether models agree and the confidence delta

### Command line

```bash
# Predict on a specific video
python src/predict.py /path/to/video.avi

# Random video from the test set
python src/predict.py
```

---

## Training

### Step 1 — Train baseline

```bash
python train_baseline.py
```

Trains R3D-18 (pretrained on Kinetics-400) for 25 epochs on UCF-101.  
Saves to `checkpoints/baseline_best.pth`. Expected val accuracy: ~83-84%.

---

### Step 2 — Precompute masks

Required before debiased training. Run once, takes ~35 minutes on RTX 4050.

```bash
python src/precompute_masks.py --split both --workers 4
```

Generates person-only and background-only versions of all videos using DeepLabV3-MobileNetV3 on GPU. Saves as `.npy` files to `data/UCF101_masked/`.

---

### Step 3 — Train debiased model

```bash
python train_debiased.py
```

Fine-tunes from `baseline_best.pth` for 10 epochs.  
Each clip is randomly one of: rgb (34%), person-only (33%), bg-only (33%).  
Saves to `checkpoints/debiased_best.pth`. Expected val accuracy: ~82%.

---

### Step 4 — Train control experiment

```bash
python train_baseline_extended.py
```

Fine-tunes from `baseline_best.pth` for 10 more epochs — same hyperparameters as debiased but **RGB only, no masking**.  
Purpose: proves the debiased model's improvement is from augmentation, not just extra training.  
Saves to `checkpoints/baseline_extended_best.pth`.

---

## Diagnostics

Measures scene bias by evaluating each model on three test variants: normal RGB, person-only (background suppressed), and background-only (person suppressed).

```bash
python src/diagnose.py --ckpt baseline_best.pth
python src/diagnose.py --ckpt debiased_best.pth
python src/diagnose.py --ckpt baseline_extended_best.pth
```

Each run saves results to `results/<model>_summary.txt`, `<model>_perclass.csv`, `<model>_bias.csv`.

---

## Visualisation

```bash
# Visualize masking on any video (runs live segmentation)
python src/visualize_masking.py --class Kayaking

# Visualize precomputed .npy masks for a specific video
python src/visualize_npy.py --class Diving --video v_Diving_g01_c01

# Find videos with the cleanest segmentation (best for demos)
python src/find_best_bg_video.py --top 20

# Generate a clean mask figure
python src/generate_mask_preview.py --class CliffDiving --video v_CliffDiving_g15_c04
```

---

## Expected Results

| Model | Val Accuracy | BG-only Accuracy | BG Bias Score |
|---|---|---|---|
| Baseline | 83.69% | 2.33% | 2.78% |
| Extended (control) | 84.64% | 3.25% | 3.84% |
| Debiased (ours) | 82.02% | 10.81% | 13.18% |

The debiased model's background-only accuracy is **4.6× higher** than baseline — it learned meaningful signal from background-suppressed clips. The control experiment (extended) shows near-identical bias to baseline, proving the improvement is specifically from masking augmentation, not extra training.

---

## Hardware

- GPU: NVIDIA GeForce RTX 4050 Laptop (6GB VRAM)
- Training: ~4 hours (baseline), ~2 hours (debiased/extended)
- Mask precomputation: ~35 minutes (both splits, GPU)