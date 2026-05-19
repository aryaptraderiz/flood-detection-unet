"""
TRAINING SCRIPT — U-Net Flood Segmentation
==========================================
INSTALL:
  pip install torch torchvision albumentations opencv-python tqdm matplotlib

CARA PAKAI:
  python train.py --data_dir path/ke/dataset --epochs 50 --batch_size 8

STRUKTUR DATASET (Kaggle faizalkarim/flood-area-segmentation):
  data/
    Image/    ← foto asli (.jpg)
    Mask/     ← mask biner (.png)
"""

import os
import argparse
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import matplotlib.pyplot as plt

# Local imports
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.unet import UNet
from utils.dataset import get_loaders
from utils.loss import BCEDiceLoss, iou_score


# ══════════════════════════════════════════
#  ARGPARSE
# ══════════════════════════════════════════
def get_args():
    p = argparse.ArgumentParser(description="Train U-Net Flood Segmentation")
    p.add_argument('--data_dir',    type=str,   default='data',  help='Path ke folder dataset')
    p.add_argument('--epochs',      type=int,   default=50)
    p.add_argument('--batch_size',  type=int,   default=8)
    p.add_argument('--lr',          type=float, default=1e-4)
    p.add_argument('--img_size',    type=int,   default=256)
    p.add_argument('--val_split',   type=float, default=0.2)
    p.add_argument('--num_workers', type=int,   default=4)
    p.add_argument('--save_dir',    type=str,   default='checkpoints')
    p.add_argument('--mask_suffix', type=str,   default='',      help='Suffix nama file mask, misal _mask')
    return p.parse_args()


# ══════════════════════════════════════════
#  TRAIN ONE EPOCH
# ══════════════════════════════════════════
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, total_iou = 0.0, 0.0

    loop = tqdm(loader, desc="  Train", leave=False)
    for imgs, masks in loop:
        imgs  = imgs.to(device)
        masks = masks.to(device)

        preds = model(imgs)
        loss  = criterion(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        iou = iou_score(preds.detach(), masks)
        total_loss += loss.item()
        total_iou  += iou.item()
        loop.set_postfix(loss=f"{loss.item():.4f}", iou=f"{iou.item():.4f}")

    n = len(loader)
    return total_loss / n, total_iou / n


# ══════════════════════════════════════════
#  VALIDATE
# ══════════════════════════════════════════
@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, total_iou = 0.0, 0.0

    for imgs, masks in tqdm(loader, desc="  Val  ", leave=False):
        imgs  = imgs.to(device)
        masks = masks.to(device)
        preds = model(imgs)
        loss  = criterion(preds, masks)
        iou   = iou_score(preds, masks)
        total_loss += loss.item()
        total_iou  += iou.item()

    n = len(loader)
    return total_loss / n, total_iou / n


# ══════════════════════════════════════════
#  PLOT & SAVE
# ══════════════════════════════════════════
def save_plot(history, save_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'],   label='Val Loss')
    ax1.set_title('Loss')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history['train_iou'], label='Train IoU')
    ax2.plot(history['val_iou'],   label='Val IoU')
    ax2.set_title('IoU Score')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curve.png'), dpi=120)
    plt.close()
    print(f"[INFO] Grafik disimpan di {save_dir}/training_curve.png")


# ══════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════
def main():
    args   = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[INFO] Device : {device}")
    if device.type == 'cuda':
        print(f"[INFO] GPU    : {torch.cuda.get_device_name(0)}")
        print(f"[INFO] VRAM   : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    os.makedirs(args.save_dir, exist_ok=True)

    # ── Data ─────────────────────────────
    train_loader, val_loader = get_loaders(
        root_dir     = args.data_dir,
        batch_size   = args.batch_size,
        val_split    = args.val_split,
        num_workers  = args.num_workers,
        mask_suffix  = args.mask_suffix,
    )

    # ── Model ────────────────────────────
    model     = UNet().to(device)
    criterion = BCEDiceLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Parameter: {total_params/1e6:.2f}M\n")

    # ── Training Loop ────────────────────
    history   = {'train_loss':[], 'val_loss':[], 'train_iou':[], 'val_iou':[]}
    best_iou  = 0.0

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch [{epoch:3d}/{args.epochs}]  LR={scheduler.get_last_lr()[0]:.2e}")

        tr_loss, tr_iou = train_epoch(model, train_loader, optimizer, criterion, device)
        vl_loss, vl_iou = val_epoch(model, val_loader, criterion, device)
        scheduler.step()

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)
        history['train_iou'].append(tr_iou)
        history['val_iou'].append(vl_iou)

        print(f"  Train → loss={tr_loss:.4f}  IoU={tr_iou:.4f}")
        print(f"  Val   → loss={vl_loss:.4f}  IoU={vl_iou:.4f}")

        # Simpan model terbaik
        if vl_iou > best_iou:
            best_iou = vl_iou
            ckpt = os.path.join(args.save_dir, 'best_model.pth')
            torch.save({
                'epoch'      : epoch,
                'model_state': model.state_dict(),
                'iou'        : best_iou,
                'args'       : vars(args),
            }, ckpt)
            print(f"  ✓ Best model disimpan (IoU={best_iou:.4f})")

        # Simpan checkpoint tiap 10 epoch
        if epoch % 10 == 0:
            ckpt = os.path.join(args.save_dir, f'epoch_{epoch:03d}.pth')
            torch.save(model.state_dict(), ckpt)

        print()

    # ── Simpan grafik ─────────────────────
    save_plot(history, args.save_dir)
    print(f"\n[SELESAI] Best Val IoU = {best_iou:.4f}")
    print(f"[SELESAI] Model tersimpan di: {args.save_dir}/best_model.pth")


if __name__ == '__main__':
    main()
