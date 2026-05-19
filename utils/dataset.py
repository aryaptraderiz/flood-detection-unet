"""
Dataset loader untuk Flood Area Segmentation
Kompatibel dengan format Kaggle: faizalkarim/flood-area-segmentation
  data/
    Image/   → foto RGB (.jpg / .png)
    Mask/    → mask biner (.png) — putih=air, hitam=bukan air
"""

import os
import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ── Augmentasi Training ──────────────────────────────────────────
TRAIN_TRANSFORM = A.Compose([
    A.Resize(256, 256),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.RandomRotate90(p=0.3),
    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, p=0.5),
    A.GaussNoise(p=0.2),
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std =(0.229, 0.224, 0.225)),
    ToTensorV2(),
], is_check_shapes=False)

# ── Transform Validasi / Inferensi ───────────────────────────────
VAL_TRANSFORM = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std =(0.229, 0.224, 0.225)),
    ToTensorV2(),
], is_check_shapes=False)


class FloodDataset(Dataset):
    """
    Struktur folder yang diharapkan:
      root_dir/
        Image/   ← foto asli
        Mask/    ← mask segmentasi (grayscale, 0=non-air, 255=air)

    Kalau nama file mask sama dengan image (hanya beda folder),
    set mask_suffix=''. Kalau ada imbuhan misal '_mask', set mask_suffix='_mask'.
    """
    def __init__(self, root_dir, transform=None, mask_suffix=''):
        self.img_dir  = os.path.join(root_dir, 'Image')
        self.mask_dir = os.path.join(root_dir, 'Mask')
        self.transform   = transform
        self.mask_suffix = mask_suffix

        exts = ('.jpg', '.jpeg', '.png', '.JPG', '.PNG')
        self.images = sorted([
            f for f in os.listdir(self.img_dir)
            if f.endswith(exts)
        ])

        if len(self.images) == 0:
            raise RuntimeError(f"Tidak ada gambar di {self.img_dir}")

        print(f"[Dataset] {len(self.images)} gambar ditemukan di {root_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name  = self.images[idx]
        stem, ext = os.path.splitext(img_name)

        img_path  = os.path.join(self.img_dir,  img_name)
        mask_name = stem + self.mask_suffix + '.png'
        mask_path = os.path.join(self.mask_dir, mask_name)

        # Fallback: coba ekstensi yang sama
        if not os.path.exists(mask_path):
            mask_path = os.path.join(self.mask_dir, img_name)

        image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        mask  = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise FileNotFoundError(f"Mask tidak ditemukan: {mask_path}")

        # Samakan ukuran mask dengan image dulu sebelum augmentasi
        if image.shape[:2] != mask.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]),
                              interpolation=cv2.INTER_NEAREST)

        # Binarisasi mask: > 127 → 1 (air), sisanya → 0
        mask = (mask > 127).astype(np.float32)

        if self.transform:
            aug   = self.transform(image=image, mask=mask)
            image = aug['image']
            mask  = aug['mask'].unsqueeze(0)   # (1, H, W)

        return image, mask


def get_loaders(root_dir, batch_size=8, val_split=0.2,
                num_workers=0, mask_suffix=''):
    """
    Buat DataLoader train & val dari satu folder.
    Split otomatis berdasarkan val_split (default 20% val).
    num_workers=0 default untuk Windows (multiprocessing lebih stabil)
    """
    import torch
    from torch.utils.data import random_split, Subset

    pin = torch.cuda.is_available()   # pin_memory hanya kalau ada GPU

    full = FloodDataset(root_dir, transform=None, mask_suffix=mask_suffix)
    n_val   = int(len(full) * val_split)
    n_train = len(full) - n_val

    train_set, val_set = random_split(full, [n_train, n_val])
    train_indices = train_set.indices
    val_indices   = val_set.indices

    train_loader = DataLoader(
        Subset(FloodDataset(root_dir, TRAIN_TRANSFORM, mask_suffix), train_indices),
        batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin
    )
    val_loader = DataLoader(
        Subset(FloodDataset(root_dir, VAL_TRANSFORM, mask_suffix), val_indices),
        batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin
    )

    print(f"[Loader] Train: {len(train_indices)} | Val: {len(val_indices)}")
    return train_loader, val_loader
