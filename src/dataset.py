"""
dataset.py — UCF101 dataset with support for precomputed masked clips.

mode='rgb'         → loads original frames from .avi
mode='person_only' → loads precomputed .npy if available, else runs masking live
mode='bg_only'     → same as above
"""

import os
import torch
from torch.utils.data import Dataset
import cv2
import numpy as np
from torchvision import transforms

MASKED_ROOT = os.path.expanduser('~/FCV_PROJECT/data/UCF101_masked')


class UCF101Dataset(Dataset):
    def __init__(self, root_dir, split_file, class_index_file,
                 clip_len=16, transform=None, mode='rgb'):
        self.root_dir   = root_dir
        self.clip_len   = clip_len
        self.transform  = transform
        self.mode       = mode

        self.class_to_idx = {}
        with open(class_index_file, 'r') as f:
            for line in f:
                idx, cname = line.strip().split()
                self.class_to_idx[cname] = int(idx) - 1

        self.samples = []
        with open(split_file, 'r') as f:
            for line in f:
                parts      = line.strip().split()
                rel_path   = parts[0]
                class_name = rel_path.split('/')[0]
                label      = self.class_to_idx[class_name]
                full_path  = os.path.join(root_dir, rel_path)
                video_name = os.path.splitext(os.path.basename(rel_path))[0]
                if os.path.exists(full_path):
                    self.samples.append((full_path, class_name, video_name, label))

        print(f"Loaded {len(self.samples)} videos from {split_file} (mode={self.mode})")

    def __len__(self):
        return len(self.samples)

    def _load_raw_frames(self, video_path):
        cap    = cv2.VideoCapture(video_path)
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            total = 1
        idxs   = np.linspace(0, max(total - 1, 0), self.clip_len, dtype=int)
        frames = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        return frames

    def _load_precomputed(self, class_name, video_name, mode):
        """Load precomputed .npy mask. Returns None if not found."""
        npy_path = os.path.join(MASKED_ROOT, mode,
                                class_name, f'{video_name}.npy')
        if os.path.exists(npy_path):
            arr = np.load(npy_path)   # (16, H, W, 3) uint8
            return [arr[i] for i in range(arr.shape[0])]
        return None

    def _apply_mode_live(self, frames, mode):
        """Fallback: run masking live if .npy not found."""
        try:
            from src.masking import process_frames_batch
            return process_frames_batch(frames, mode)
        except Exception:
            try:
                from masking import process_frames_batch
                return process_frames_batch(frames, mode)
            except Exception:
                return frames   # last resort: return original

    def __getitem__(self, idx):
        video_path, class_name, video_name, label = self.samples[idx]

        if self.mode == 'rgb':
            frames = self._load_raw_frames(video_path)
        else:
            # Try precomputed first (fast), fall back to live masking
            frames = self._load_precomputed(class_name, video_name, self.mode)
            if frames is None:
                raw    = self._load_raw_frames(video_path)
                frames = self._apply_mode_live(raw, self.mode)

        if self.transform:
            frames = [self.transform(f) for f in frames]
        else:
            to_tensor = transforms.ToTensor()
            frames    = [to_tensor(f) for f in frames]

        clip = torch.stack(frames, dim=0)   # (T, C, H, W)
        clip = clip.permute(1, 0, 2, 3)     # (C, T, H, W)
        return clip, label


def get_transforms(split='train'):
    if split == 'train':
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((128, 171)),
            transforms.RandomCrop((112, 112)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3,
                                   contrast=0.3,
                                   saturation=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((128, 171)),
            transforms.CenterCrop((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])