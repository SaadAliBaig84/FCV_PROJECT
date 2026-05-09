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
DATA_ROOT  = os.path.expanduser('~/FCV_PROJECT/data/UCF101/UCF-101')
SPLIT_ROOT = os.path.expanduser('~/FCV_PROJECT/data/UCF101TrainTestSplits-RecognitionTask/ucfTrainTestlist')
CKPT_DIR   = os.path.expanduser('~/FCV_PROJECT/checkpoints')
LOG_DIR    = os.path.expanduser('~/FCV_PROJECT/results')
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ── Hyperparameters ────────────────────────────────────────────────────
BATCH_SIZE    = 16
NUM_EPOCHS    = 25      # more epochs; cosine LR makes later epochs still useful
WARMUP_EPOCHS = 3       # freeze backbone, train FC head only first
LR_HEAD       = 1e-3    # learning rate for the new FC head
LR_BACKBONE   = 1e-4    # much smaller LR for pretrained backbone weights
WEIGHT_DECAY  = 1e-4
CLIP_GRAD     = 5.0     # gradient clipping max norm
CLIP_LEN      = 16
NUM_WORKERS   = 4
DEVICE        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CKPT_BEST   = os.path.join(CKPT_DIR, 'baseline_best.pth')
CKPT_LATEST = os.path.join(CKPT_DIR, 'baseline_latest.pth')


# ── Helpers ────────────────────────────────────────────────────────────

def freeze_backbone(model):
    """Freeze everything except the FC head."""
    for name, param in model.named_parameters():
        param.requires_grad = ('fc' in name)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [warmup] backbone frozen — {trainable:,} trainable params (FC only)")


def unfreeze_backbone(model):
    """Unfreeze all parameters for full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [unfreeze] full model — {trainable:,} trainable params")


def make_optimizer(model, warmup=False):
    """
    Differential learning rates:
      - FC head  → LR_HEAD
      - Backbone → LR_BACKBONE  (ignored during warmup since backbone is frozen)
    """
    head_params     = [p for n, p in model.named_parameters() if 'fc' in n and p.requires_grad]
    backbone_params = [p for n, p in model.named_parameters() if 'fc' not in n and p.requires_grad]

    param_groups = [{'params': head_params, 'lr': LR_HEAD}]
    if backbone_params:
        param_groups.append({'params': backbone_params, 'lr': LR_BACKBONE})

    return AdamW(param_groups, weight_decay=WEIGHT_DECAY)


def save_checkpoint(path, epoch, model, optimizer, scheduler, best_acc):
    torch.save({
        'epoch':                epoch,
        'model_state_dict':     model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_acc':             best_acc,
        'num_classes':          101,
    }, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    if optimizer and 'optimizer_state_dict' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    if scheduler and 'scheduler_state_dict' in ckpt:
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
    print(f"  Resumed from epoch {ckpt['epoch']} (best_acc={ckpt['best_acc']:.4f})")
    return ckpt['epoch'], ckpt['best_acc']


# ── Train / Val ────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, epoch, total_epochs):
    model.train()
    total_loss, correct, total = 0, 0, 0
    pbar = tqdm(loader, desc=f'Epoch {epoch}/{total_epochs} [train]')

    for clips, labels in pbar:
        clips, labels = clips.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(clips)
        loss = criterion(outputs, labels)
        loss.backward()

        # Gradient clipping prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)

        optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix(loss=f'{loss.item():.3f}', acc=f'{correct/total:.3f}')

    return total_loss / len(loader), correct / total


def validate(model, loader, criterion, epoch, total_epochs):
    model.eval()
    total_loss, correct, total = 0, 0, 0

    with torch.no_grad():
        pbar = tqdm(loader, desc=f'Epoch {epoch}/{total_epochs} [val]  ')
        for clips, labels in pbar:
            clips, labels = clips.to(DEVICE), labels.to(DEVICE)
            outputs = model(clips)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            pbar.set_postfix(acc=f'{correct/total:.3f}')

    return total_loss / len(loader), correct / total


# ── Main ───────────────────────────────────────────────────────────────

def main():
    print(f"Device : {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU    : {torch.cuda.get_device_name(0)}")

    # ── Datasets ───────────────────────────────────────────────────────
    train_dataset = UCF101Dataset(
        root_dir=DATA_ROOT,
        split_file=os.path.join(SPLIT_ROOT, 'trainlist01.txt'),
        class_index_file=os.path.join(SPLIT_ROOT, 'classInd.txt'),
        clip_len=CLIP_LEN,
        transform=get_transforms('train'),
    )
    val_dataset = UCF101Dataset(
        root_dir=DATA_ROOT,
        split_file=os.path.join(SPLIT_ROOT, 'testlist01.txt'),
        class_index_file=os.path.join(SPLIT_ROOT, 'classInd.txt'),
        clip_len=CLIP_LEN,
        transform=get_transforms('test'),
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # ── Model ──────────────────────────────────────────────────────────
    model = get_model(num_classes=101, pretrained=True).to(DEVICE)

    # Phase 1: warmup — only train the FC head
    freeze_backbone(model)
    optimizer = make_optimizer(model, warmup=True)

    # Cosine annealing over the full training run (after warmup)
    # T_max = epochs remaining after warmup
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - WARMUP_EPOCHS, eta_min=1e-6)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # label smoothing helps generalisation

    # ── Resume from latest checkpoint if it exists ─────────────────────
    start_epoch = 1
    best_acc    = 0.0
    if os.path.exists(CKPT_LATEST):
        ans = input(f"\nFound existing checkpoint. Resume? [y/N]: ").strip().lower()
        if ans == 'y':
            start_epoch, best_acc = load_checkpoint(CKPT_LATEST, model, optimizer, scheduler)
            start_epoch += 1  # continue from next epoch

    # ── Training loop ──────────────────────────────────────────────────
    log_path  = os.path.join(LOG_DIR, 'baseline_train_log.csv')
    write_mode = 'a' if start_epoch > 1 else 'w'

    print(f"\nTraining for {NUM_EPOCHS} epochs "
          f"({WARMUP_EPOCHS} warmup + {NUM_EPOCHS - WARMUP_EPOCHS} full fine-tune)")
    print(f"LR: head={LR_HEAD}, backbone={LR_BACKBONE} | "
          f"Scheduler: CosineAnnealing | Grad clip: {CLIP_GRAD}\n")

    with open(log_path, write_mode) as log:
        if write_mode == 'w':
            log.write('epoch,phase,train_loss,train_acc,val_loss,val_acc,lr_head\n')

        for epoch in range(start_epoch, NUM_EPOCHS + 1):

            # ── Phase transition: unfreeze backbone after warmup ────────
            if epoch == WARMUP_EPOCHS + 1:
                print(f"\n{'─'*55}")
                print(f"  Warmup done. Unfreezing backbone for full fine-tuning.")
                print(f"{'─'*55}\n")
                unfreeze_backbone(model)
                # Rebuild optimizer with both param groups
                optimizer = make_optimizer(model, warmup=False)
                # Reset scheduler for the remaining epochs
                scheduler = CosineAnnealingLR(
                    optimizer, T_max=NUM_EPOCHS - WARMUP_EPOCHS, eta_min=1e-6)

            phase = 'warmup' if epoch <= WARMUP_EPOCHS else 'finetune'

            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, epoch, NUM_EPOCHS)
            va_loss, va_acc = validate(model, val_loader, criterion, epoch, NUM_EPOCHS)

            # Step scheduler only after warmup
            if epoch > WARMUP_EPOCHS:
                scheduler.step()

            current_lr = optimizer.param_groups[0]['lr']
            print(f'\nEpoch {epoch:02d}/{NUM_EPOCHS} [{phase}] | '
                  f'Train loss={tr_loss:.4f} acc={tr_acc:.4f} | '
                  f'Val loss={va_loss:.4f} acc={va_acc:.4f} | '
                  f'lr={current_lr:.2e}')

            log.write(f'{epoch},{phase},{tr_loss:.4f},{tr_acc:.4f},'
                      f'{va_loss:.4f},{va_acc:.4f},{current_lr:.2e}\n')
            log.flush()

            # Save best checkpoint
            if va_acc > best_acc:
                best_acc = va_acc
                save_checkpoint(CKPT_BEST, epoch, model, optimizer, scheduler, best_acc)
                print(f'  ✓ New best — saved checkpoint (val_acc={best_acc:.4f})')

            # Save latest every epoch (safe resume)
            save_checkpoint(CKPT_LATEST, epoch, model, optimizer, scheduler, best_acc)

    print(f'\nTraining complete. Best val acc: {best_acc:.4f}')
    print(f'Log        : {log_path}')
    print(f'Best ckpt  : {CKPT_BEST}')


if __name__ == '__main__':
    main()