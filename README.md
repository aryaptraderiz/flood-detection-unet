# 🌊 Flood Detection System — U-Net CNN

Sistem deteksi ketinggian banjir secara real-time menggunakan deep learning (U-Net) dan OpenCV. Model mampu melakukan segmentasi area air dari feed kamera secara langsung dengan alarm suara adaptif.

---

## 📸 Demo

> Arahkan kamera ke area yang ingin dideteksi → sistem otomatis mengenali area air dan menampilkan level ketinggian secara real-time.

---

## 🧠 Arsitektur

- **Model**: U-Net (Encoder-Decoder dengan skip connections)
- **Framework**: PyTorch
- **Input**: RGB frame dari kamera (256×256)
- **Output**: Binary segmentation mask (air vs non-air)
- **Loss Function**: BCE + Dice Loss
- **Metric**: IoU Score

---

## 📁 Struktur Proyek

```
flood-detection-unet/
├── models/
│   └── unet.py          # Arsitektur U-Net
├── utils/
│   ├── dataset.py       # Dataset loader + augmentasi
│   └── loss.py          # BCE + Dice Loss
├── train.py             # Script training
├── detect.py            # Real-time deteksi dari kamera
├── run.bat              # Jalankan deteksi dengan 1 klik (Windows)
└── README.md
```

---

## ⚙️ Requirements

```
Python 3.11
torch + torchvision (CUDA 12.1)
opencv-python
albumentations
pygame
tqdm
matplotlib
```

Install:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install albumentations opencv-python pygame tqdm matplotlib
```

---

## 🗂️ Dataset

Dataset yang digunakan: [Flood Area Segmentation — Kaggle](https://www.kaggle.com/datasets/faizalkarim/flood-area-segmentation)

Struktur folder dataset:
```
data/
├── Image/    ← foto asli (.jpg)
└── Mask/     ← mask segmentasi biner (.png)
```

---

## 🏋️ Training

```bash
python train.py --data_dir data --epochs 50 --batch_size 8
```

| Parameter | Default | Keterangan |
|---|---|---|
| `--data_dir` | `data` | Path ke folder dataset |
| `--epochs` | `50` | Jumlah epoch training |
| `--batch_size` | `8` | Batch size (kurangi jika VRAM kecil) |
| `--lr` | `1e-4` | Learning rate |

Model terbaik otomatis disimpan di `checkpoints/best_model.pth`.

**Hasil training:**
- Val IoU: **0.7768**
- GPU: NVIDIA GeForce RTX 3060 Laptop
- Durasi: ~20 menit (50 epoch)

---

## 🎥 Real-time Deteksi

```bash
python detect.py --model checkpoints/best_model.pth --threshold 0.3
```

Atau klik dua kali `run.bat` (Windows).

**Fitur:**
- ✅ Segmentasi area air real-time (U-Net CNN)
- ✅ Zona deteksi (ROI) yang bisa digeser & di-resize dengan mouse
- ✅ Alarm suara adaptif — makin tinggi level, makin cepat & kencang
- ✅ Scale bar & status (AMAN / WASPADA / BAHAYA / DARURAT)
- ✅ FPS counter
- ✅ Screenshot dengan tombol `S`

**Tombol:**
| Tombol | Fungsi |
|---|---|
| `M` | Mute/unmute alarm |
| `S` | Screenshot |
| `Q` | Keluar |
| Drag kotak | Pindah zona deteksi |
| Drag pojok | Resize zona deteksi |

---

## 📊 Status Level Air

| Status | Range | Alarm |
|---|---|---|
| 🟢 AMAN | < 20% | Tidak ada |
| 🟡 WASPADA | 20–45% | Tit... (lambat) |
| 🔴 BAHAYA | 45–70% | Tit-tit (sedang) |
| 🚨 DARURAT | > 70% | TitTitTit (cepat) |

---

## 👤 Author

**Aryap Traderiz**
- GitHub: [@aryaptraderiz](https://github.com/aryaptraderiz)

---

## 📄 License

MIT License
