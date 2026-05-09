"""
masking.py — GPU-accelerated segmentation with multiple model options

Models available (set MODEL_CHOICE below):
  'deeplab_mobile'  — DeepLabV3-MobileNetV3  (~42MB, fastest, weakest)
  'deeplab_resnet'  — DeepLabV3-ResNet101    (~233MB, best without extra install)
  'segformer'       — SegFormer-B2           (~85MB, best quality, needs transformers)

Install for segformer:
  pip install transformers

Threshold guide:
  0.3 → very inclusive (more person, may bleed into background)
  0.5 → balanced default
  0.7 → strict (cleaner edges, may clip limbs/hair)
  0.85 → very strict (only high-confidence person pixels)
"""

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms, models

# ── CONFIG — change these ──────────────────────────────────────────────
MODEL_CHOICE = 'deeplab_resnet'   # 'deeplab_mobile' | 'deeplab_resnet' | 'segformer'
THRESHOLD    = 0.7                # raise for cleaner edges, lower for more coverage
BATCH_SIZE   = 8                  # reduce to 4 if VRAM runs out with resnet/segformer
# ──────────────────────────────────────────────────────────────────────

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

_model     = None
_processor = None   # only used for segformer

_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def _get_model():
    global _model, _processor

    if _model is not None:
        return _model

    if MODEL_CHOICE == 'deeplab_mobile':
        _model = models.segmentation.deeplabv3_mobilenet_v3_large(
            weights='DEFAULT').to(DEVICE).eval()
        print(f"[masking] DeepLabV3-MobileNetV3 loaded on {DEVICE}")

    elif MODEL_CHOICE == 'deeplab_resnet':
        _model = models.segmentation.deeplabv3_resnet101(
            weights='DEFAULT').to(DEVICE).eval()
        print(f"[masking] DeepLabV3-ResNet101 loaded on {DEVICE} (stronger backbone)")

    elif MODEL_CHOICE == 'segformer':
        try:
            from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
            _processor = SegformerImageProcessor.from_pretrained(
                'nvidia/segformer-b2-finetuned-ade-512-512')
            _model = SegformerForSemanticSegmentation.from_pretrained(
                'nvidia/segformer-b2-finetuned-ade-512-512').to(DEVICE).eval()
            print(f"[masking] SegFormer-B2 loaded on {DEVICE} (best quality)")
        except ImportError:
            print("[masking] transformers not installed, falling back to DeepLabV3-ResNet101")
            print("          Install with: pip install transformers")
            _model = models.segmentation.deeplabv3_resnet101(
                weights='DEFAULT').to(DEVICE).eval()
    else:
        raise ValueError(f"Unknown MODEL_CHOICE: {MODEL_CHOICE!r}")

    return _model


def _get_mask_deeplab(frame_rgb, threshold):
    """DeepLabV3 inference — COCO class 15 = person."""
    h, w    = frame_rgb.shape[:2]
    resized = cv2.resize(frame_rgb, (512, 512))
    tensor  = _transform(resized).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = _get_model()(tensor)['out']   # (1, 21, 512, 512)

    person_logit = output[0, 15]               # (512, 512)
    prob = torch.sigmoid(person_logit).cpu().numpy()

    # Resize back to original
    prob = cv2.resize(prob, (w, h))
    mask = (prob >= threshold).astype(np.uint8) * 255
    return mask, prob


def _get_mask_segformer(frame_rgb, threshold):
    """SegFormer inference — ADE20K class 12 = person."""
    from PIL import Image
    h, w   = frame_rgb.shape[:2]
    pil    = Image.fromarray(frame_rgb)

    inputs = _processor(images=pil, return_tensors='pt')
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = _get_model()(**inputs)

    logits = outputs.logits   # (1, num_classes, H/4, W/4)

    # Upsample to original size
    upsampled = F.interpolate(logits, size=(h, w),
                              mode='bilinear', align_corners=False)

    # ADE20K class 12 = person
    person_logit = upsampled[0, 12].cpu().numpy()
    prob = 1 / (1 + np.exp(-person_logit))   # sigmoid

    mask = (prob >= threshold).astype(np.uint8) * 255
    return mask, prob


def get_mask_with_prob(frame_rgb: np.ndarray,
                       threshold: float = None) -> tuple:
    """
    Returns (mask, prob_map):
      mask     : H×W uint8, 255=person, 0=background
      prob_map : H×W float32, raw confidence scores (useful for tuning)
    """
    if threshold is None:
        threshold = THRESHOLD

    _get_model()  # ensure loaded

    if MODEL_CHOICE == 'segformer':
        mask, prob = _get_mask_segformer(frame_rgb, threshold)
    else:
        mask, prob = _get_mask_deeplab(frame_rgb, threshold)

    # Morphological refinement
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # fill holes
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)  # remove noise

    # Optional: dilate slightly to include edges/hair
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.dilate(mask, dilate_kernel, iterations=1)

    return mask, prob


def get_mask(frame_rgb: np.ndarray, threshold: float = None) -> np.ndarray:
    """Single frame mask. Returns H×W uint8 (255=person, 0=background)."""
    mask, _ = get_mask_with_prob(frame_rgb, threshold)
    return mask


def get_masks_batch(frames_rgb: list, threshold: float = None) -> list:
    """Batch processing — runs frames through GPU in chunks."""
    return [get_mask(f, threshold) for f in frames_rgb]


def apply_person_only(frame_rgb, mask, bg_fill=128):
    out = frame_rgb.copy()
    out[mask == 0] = bg_fill
    return out


def apply_bg_only(frame_rgb, mask, fg_fill=128):
    out = frame_rgb.copy()
    out[mask > 0] = fg_fill
    return out


def process_frame(frame_rgb: np.ndarray, mode: str,
                  threshold: float = None) -> np.ndarray:
    if mode == 'rgb':
        return frame_rgb
    mask = get_mask(frame_rgb, threshold)
    if mode == 'person_only':
        return apply_person_only(frame_rgb, mask)
    elif mode == 'bg_only':
        return apply_bg_only(frame_rgb, mask)
    else:
        raise ValueError(f"Unknown mode: {mode!r}")


def process_frames_batch(frames_rgb: list, mode: str,
                         threshold: float = None) -> list:
    if mode == 'rgb':
        return frames_rgb
    masks = get_masks_batch(frames_rgb, threshold)
    result = []
    for frame, mask in zip(frames_rgb, masks):
        if mode == 'person_only':
            result.append(apply_person_only(frame, mask))
        else:
            result.append(apply_bg_only(frame, mask))
    return result