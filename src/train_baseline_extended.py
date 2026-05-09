"""
train_baseline_extended.py — Fine-tune baseline for 10 more epochs on RGB only

Purpose: Control experiment to isolate debiasing effect.
If this run does NOT show semantic coherence improvement,
it proves the debiased model's improvement is due to masking augmentation,
not just additional fine-tuning.

Reads from  : checkpoints/baseline_best.pth         (never touched)
Saves to    : checkpoints/baseline_extended_best.pth
              checkpoints/baseline_extended_latest.pth
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.dataset import UCF101Dataset, get_transforms
from src.model import get_model

# ── Paths ──────────────────────────────────────────────────────────────
DATA_ROOT        = os.path.expanduser('~/FCV_PROJECT/data/UCF101/UCF-101')
SPLIT_ROOT       = os.path.expanduser('~/FCV_PROJECT/data/UCF101TrainTestSplits-RecognitionTask/ucfTrainTestlist')
CKPT_DIR         = os.path.expanduser('~/FCV_PROJECT/checkpoints')
LOG_DIR          = os.path.expanduser('~/FCV_PROJECT/results')
BASELINE_CKPT    = os.path.join(CKPT_DIR, 'baseline_best.pth')          # READ ONLY
EXTENDED_BEST    = os.path.join(CKPT_DIR, 'baseline_extended_best.pth')
EXTENDED_LATEST  = os.path.join(CKPT_DIR, 'baseline_extended_latest.pth')
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(LOG_DIR,  exist_ok=True)

# ── Hyperparameters — identical to train_debiased.py ──────────────────
BATCH_SIZE   = 16
NUM_EPOCHS   = 10
LR_HEAD      = 5e-4
LR_BACKBONE  = 5e-5
WEIGHT_DECAY = 1e-4
CLIP_GRAD    = 5.0
CLIP_LEN     = 16
NUM_WORKERS  = 4
DEVICE       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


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
        'training':             'baseline_extended_rgb_only',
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


def main():
    print(f"\n{'='*60}")
    print(f"  Baseline Extended Training — RGB Only (Control Experiment)")
    print(f"{'='*60}")
    print(f"  Device      : {DEVICE}")
    if torch.cuda.is_available():
        print(f"  GPU         : {torch.cuda.get_device_name(0)}")
    print(f"  Start from  : {BASELINE_CKPT}  [READ ONLY]")
    print(f"  Output      : {EXTENDED_BEST}")
    print(f"  Data        : RGB only — NO masking augmentation")
    print(f"  Purpose     : Control experiment to isolate debiasing effect")
    print(f"{'='*60}\n")

    # Load baseline weights
    model = get_model(num_classes=101, pretrained=False).to(DEVICE)
    ckpt  = torch.load(BASELINE_CKPT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    baseline_acc = ckpt.get('best_acc', 0.0)
    print(f"  Loaded baseline weights (val_acc={baseline_acc:.4f})")
    print(f"  baseline_best.pth will NOT be modified.\n")

    # Datasets — plain RGB, no masking
    train_dataset = UCF101Dataset(
        root_dir=DATA_ROOT,
        split_file=os.path.join(SPLIT_ROOT, 'trainlist01.txt'),
        class_index_file=os.path.join(SPLIT_ROOT, 'classInd.txt'),
        clip_len=CLIP_LEN,
        transform=get_transforms('train'),
        mode='rgb',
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
    log_path = os.path.join(LOG_DIR, 'baseline_extended_train_log.csv')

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
                save_checkpoint(EXTENDED_BEST, epoch, model,
                                optimizer, scheduler, best_acc)
                print(f'  ✓ New best (val_acc={best_acc:.4f})')

            save_checkpoint(EXTENDED_LATEST, epoch, model,
                            optimizer, scheduler, best_acc)

    print(f'\n{"="*60}')
    print(f'  Control experiment complete.')
    print(f'  Original baseline acc : {baseline_acc:.4f}')
    print(f'  Extended RGB-only acc : {best_acc:.4f}')
    print(f'  Difference            : {best_acc - baseline_acc:+.4f}')
    print(f'\n  Now run diagnose.py on all three checkpoints:')
    print(f'  python src/diagnose.py --ckpt baseline_best.pth')
    print(f'  python src/diagnose.py --ckpt debiased_best.pth')
    print(f'  python src/diagnose.py --ckpt baseline_extended_best.pth')
    print(f'{"="*60}\n')


if __name__ == '__main__':
    main()