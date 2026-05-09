"""
train_debiased.py — Scene-Debiased Fine-tuning for UCF-101

Reads from  : checkpoints/baseline_best.pth          (never touched)
              data/UCF101_masked/person_only/*.npy    (precomputed)
              data/UCF101_masked/bg_only/*.npy        (precomputed)
Saves to    : checkpoints/debiased_best.pth
              checkpoints/debiased_latest.pth

Each training clip is randomly one of:
  rgb         (34%) — normal frames from original video
  person_only (33%) — loaded from precomputed .npy (no GPU seg at runtime)
  bg_only     (33%) — loaded from precomputed .npy (no GPU seg at runtime)

Val set always uses plain RGB — directly comparable to baseline 83.69%.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
import torch
import torch.nn as nn
import numpy as np
import cv2
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import transforms
from tqdm import tqdm

from src.dataset import UCF101Dataset, get_transforms
from src.model import get_model

# ── Paths ──────────────────────────────────────────────────────────────
DATA_ROOT       = os.path.expanduser('~/FCV_PROJECT/data/UCF101/UCF-101')
MASKED_ROOT     = os.path.expanduser('~/FCV_PROJECT/data/UCF101_masked')
SPLIT_ROOT      = os.path.expanduser('~/FCV_PROJECT/data/UCF101TrainTestSplits-RecognitionTask/ucfTrainTestlist')
CKPT_DIR        = os.path.expanduser('~/FCV_PROJECT/checkpoints')
LOG_DIR         = os.path.expanduser('~/FCV_PROJECT/results')
BASELINE_CKPT   = os.path.join(CKPT_DIR, 'baseline_best.pth')
DEBIASED_BEST   = os.path.join(CKPT_DIR, 'debiased_best.pth')
DEBIASED_LATEST = os.path.join(CKPT_DIR, 'debiased_latest.pth')
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(LOG_DIR,  exist_ok=True)

# ── Hyperparameters ────────────────────────────────────────────────────
BATCH_SIZE   = 16
NUM_EPOCHS   = 10
LR_HEAD      = 5e-4
LR_BACKBONE  = 5e-5
WEIGHT_DECAY = 1e-4
CLIP_GRAD    = 5.0
CLIP_LEN     = 16
NUM_WORKERS  = 4       # fast — just reading .npy files, no GPU seg
DEVICE       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Augmentation mix ───────────────────────────────────────────────────
P_RGB         = 0.34
P_PERSON_ONLY = 0.33
P_BG_ONLY     = 0.33


# ── Dataset ────────────────────────────────────────────────────────────

class DebiasedUCF101Dataset(Dataset):
    """
    Randomly serves one of three clip variants per sample:
      rgb         — decoded from original .avi
      person_only — loaded from precomputed .npy
      bg_only     — loaded from precomputed .npy

    Falls back to rgb if a .npy file is missing.
    Set augment=False for val (always returns rgb).
    """

    def __init__(self, root_dir, masked_root, split_file,
                 class_index_file, clip_len=16, transform=None, augment=True):
        self.root_dir    = root_dir
        self.masked_root = masked_root
        self.clip_len    = clip_len
        self.transform   = transform
        self.augment     = augment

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

        print(f"Loaded {len(self.samples)} videos (augment={augment})")

    def _random_mode(self):
        r = random.random()
        if r < P_RGB:
            return 'rgb'
        elif r < P_RGB + P_PERSON_ONLY:
            return 'person_only'
        else:
            return 'bg_only'

    def _load_raw_frames(self, video_path):
        cap    = cv2.VideoCapture(video_path)
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idxs   = np.linspace(0, max(total - 1, 0), self.clip_len, dtype=int)
        frames = []
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret or frame is None:
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        return frames

    def _load_precomputed(self, class_name, video_name, mode):
        npy_path = os.path.join(self.masked_root, mode,
                                class_name, f'{video_name}.npy')
        if os.path.exists(npy_path):
            arr = np.load(npy_path)        # (16, H, W, 3) uint8
            return [arr[i] for i in range(arr.shape[0])]
        return None   # triggers rgb fallback

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, class_name, video_name, label = self.samples[idx]

        mode = self._random_mode() if self.augment else 'rgb'

        if mode in ('person_only', 'bg_only'):
            frames = self._load_precomputed(class_name, video_name, mode)
            if frames is None:
                frames = self._load_raw_frames(video_path)  # fallback
        else:
            frames = self._load_raw_frames(video_path)

        if self.transform:
            frames = [self.transform(f) for f in frames]
        else:
            to_tensor = transforms.ToTensor()
            frames    = [to_tensor(f) for f in frames]

        clip = torch.stack(frames, dim=0)   # (T, C, H, W)
        clip = clip.permute(1, 0, 2, 3)     # (C, T, H, W)
        return clip, label


# ── Helpers ────────────────────────────────────────────────────────────

def make_optimizer(model):
    head_params     = [p for n, p in model.named_parameters() if 'fc' in n]
    backbone_params = [p for n, p in model.named_parameters() if 'fc' not in n]
    return AdamW([
        {'params': head_params,     'lr': LR_HEAD},
        {'params': backbone_params, 'lr': LR_BACKBONE},
    ], weight_decay=WEIGHT_DECAY)


def save_checkpoint(path, epoch, model, optimizer, scheduler, best_acc):
    torch.save({
        'epoch':                epoch,
        'model_state_dict':     model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_acc':             best_acc,
        'num_classes':          101,
        'training':             'debiased',
    }, path)


def train_one_epoch(model, loader, criterion, optimizer, epoch):
    model.train()
    total_loss, correct, total = 0, 0, 0
    pbar = tqdm(loader, desc=f'Epoch {epoch}/{NUM_EPOCHS} [train]')
    for clips, labels in pbar:
        clips, labels = clips.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(clips)
        loss    = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
        optimizer.step()
        total_loss += loss.item()
        correct    += (outputs.argmax(1) == labels).sum().item()
        total      += labels.size(0)
        pbar.set_postfix(loss=f'{loss.item():.3f}', acc=f'{correct/total:.3f}')
    return total_loss / len(loader), correct / total


def validate(model, loader, criterion, epoch):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        pbar = tqdm(loader, desc=f'Epoch {epoch}/{NUM_EPOCHS} [val]  ')
        for clips, labels in pbar:
            clips, labels = clips.to(DEVICE), labels.to(DEVICE)
            outputs    = model(clips)
            loss       = criterion(outputs, labels)
            total_loss += loss.item()
            correct    += (outputs.argmax(1) == labels).sum().item()
            total      += labels.size(0)
            pbar.set_postfix(acc=f'{correct/total:.3f}')
    return total_loss / len(loader), correct / total


# ── Main ───────────────────────────────────────────────────────────────

def main():
    print(f"\n{'='*58}")
    print(f"  Debiased Training — UCF-101")
    print(f"{'='*58}")
    print(f"  Device   : {DEVICE}")
    if torch.cuda.is_available():
        print(f"  GPU      : {torch.cuda.get_device_name(0)}")
    print(f"  Baseline : {BASELINE_CKPT}  [READ ONLY]")
    print(f"  Output   : {DEBIASED_BEST}")
    print(f"  Mix      : rgb={P_RGB:.0%} | person_only={P_PERSON_ONLY:.0%} | bg_only={P_BG_ONLY:.0%}")
    print(f"{'='*58}\n")

    # Verify precomputed masks exist
    for mode in ('person_only', 'bg_only'):
        path = os.path.join(MASKED_ROOT, mode)
        if not os.path.exists(path):
            print(f"ERROR: {path} not found.")
            print("Run first: python src/precompute_masks.py --split train")
            sys.exit(1)

    # Load baseline weights into fresh model
    model = get_model(num_classes=101, pretrained=False).to(DEVICE)
    ckpt  = torch.load(BASELINE_CKPT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    baseline_acc = ckpt.get('best_acc', 0.0)
    print(f"  Loaded baseline weights (val_acc={baseline_acc:.4f})")
    print(f"  baseline_best.pth will NOT be modified.\n")

    # Datasets
    train_dataset = DebiasedUCF101Dataset(
        root_dir=DATA_ROOT,
        masked_root=MASKED_ROOT,
        split_file=os.path.join(SPLIT_ROOT, 'trainlist01.txt'),
        class_index_file=os.path.join(SPLIT_ROOT, 'classInd.txt'),
        clip_len=CLIP_LEN,
        transform=get_transforms('train'),
        augment=True,
    )
    val_dataset = UCF101Dataset(
        root_dir=DATA_ROOT,
        split_file=os.path.join(SPLIT_ROOT, 'testlist01.txt'),
        class_index_file=os.path.join(SPLIT_ROOT, 'classInd.txt'),
        clip_len=CLIP_LEN,
        transform=get_transforms('test'),
        mode='rgb',
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=NUM_WORKERS,
                              pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=NUM_WORKERS,
                              pin_memory=True)

    optimizer = make_optimizer(model)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_acc = 0.0
    log_path = os.path.join(LOG_DIR, 'debiased_train_log.csv')

    with open(log_path, 'w') as log:
        log.write('epoch,train_loss,train_acc,val_loss,val_acc,lr\n')

        for epoch in range(1, NUM_EPOCHS + 1):
            tr_loss, tr_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, epoch)
            va_loss, va_acc = validate(
                model, val_loader, criterion, epoch)
            scheduler.step()

            lr = optimizer.param_groups[0]['lr']
            print(f'\nEpoch {epoch:02d}/{NUM_EPOCHS} | '
                  f'Train loss={tr_loss:.4f} acc={tr_acc:.4f} | '
                  f'Val loss={va_loss:.4f} acc={va_acc:.4f} | '
                  f'lr={lr:.2e}')

            log.write(f'{epoch},{tr_loss:.4f},{tr_acc:.4f},'
                      f'{va_loss:.4f},{va_acc:.4f},{lr:.2e}\n')
            log.flush()

            if va_acc > best_acc:
                best_acc = va_acc
                save_checkpoint(DEBIASED_BEST, epoch, model,
                                optimizer, scheduler, best_acc)
                print(f'  ✓ New best debiased model (val_acc={best_acc:.4f})')

            save_checkpoint(DEBIASED_LATEST, epoch, model,
                            optimizer, scheduler, best_acc)

    print(f'\n{"="*58}')
    print(f'  Training complete.')
    print(f'  Baseline acc  : {baseline_acc:.4f}')
    print(f'  Debiased acc  : {best_acc:.4f}')
    print(f'  Difference    : {best_acc - baseline_acc:+.4f}')
    print(f'  Log           : {log_path}')
    print(f'  Checkpoint    : {DEBIASED_BEST}')
    print(f'{"="*58}\n')


if __name__ == '__main__':
    main()