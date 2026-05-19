"""
REAL-TIME FLOOD DETECTION — U-Net + OpenCV
==========================================
Setelah training selesai, jalankan ini untuk deteksi real-time dari kamera.

CARA PAKAI:
  python detect.py --model checkpoints/best_model.pth

TOMBOL:
  M = mute/unmute alarm
  S = screenshot
  Q = keluar
"""

import os
import sys
import cv2
import numpy as np
import torch
import pygame
import threading
import time
from datetime import datetime
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.unet import UNet

# ══════════════════════════════════════════
#  ARGPARSE
# ══════════════════════════════════════════
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model',       type=str, default='checkpoints/best_model.pth')
    p.add_argument('--camera',      type=int, default=0)
    p.add_argument('--threshold',   type=float, default=0.5,  help='Threshold segmentasi (0-1)')
    p.add_argument('--img_size',    type=int, default=256)
    return p.parse_args()

# ══════════════════════════════════════════
#  KONFIGURASI
# ══════════════════════════════════════════
BATAS_WASPADA = 20   # % area air
BATAS_BAHAYA  = 45
BATAS_DARURAT = 70

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SMOOTH_N = 5

# ══════════════════════════════════════════
#  ALARM
# ══════════════════════════════════════════
pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=256)
pygame.mixer.init()

def buat_beep(freq=880, durasi_ms=120, volume=1.0):
    sr  = 44100
    n   = int(sr * durasi_ms / 1000)
    t   = np.linspace(0, durasi_ms/1000, n, endpoint=False)
    env = np.ones(n)
    f   = min(int(n*0.1), 50)
    env[:f]  = np.linspace(0, 1, f)
    env[-f:] = np.linspace(1, 0, f)
    mono   = (np.sin(2*np.pi*freq*t) * env * 32767 * volume).astype(np.int16)
    return pygame.sndarray.make_sound(np.column_stack((mono, mono)))

BEEPS = {
    "WASPADA": buat_beep(900,  130, 0.7),
    "BAHAYA" : buat_beep(1200, 110, 1.0),
    "DARURAT": buat_beep(1600, 80,  1.0),
}

state = {"level": 0.0, "status": "AMAN", "mute": False, "history": []}
alarm_running = True

def alarm_thread():
    last = 0.0
    while alarm_running:
        if state["mute"] or state["status"] == "AMAN":
            time.sleep(0.05)
            continue
        interval = max(0.12, 2.0 - (state["level"] / 100) * 1.88)
        if time.time() - last >= interval:
            BEEPS.get(state["status"], BEEPS["WASPADA"]).play()
            last = time.time()
        time.sleep(0.02)

threading.Thread(target=alarm_thread, daemon=True).start()

# ══════════════════════════════════════════
#  STATUS
# ══════════════════════════════════════════
def get_status_color(pct):
    if pct < BATAS_WASPADA:
        return "AMAN",    (0, 200,   0)
    elif pct < BATAS_BAHAYA:
        return "WASPADA", (0, 200, 255)
    elif pct < BATAS_DARURAT:
        return "BAHAYA",  (0,  80, 220)
    else:
        return "DARURAT", (0,   0, 200)

# ══════════════════════════════════════════
#  PREPROCESSING
# ══════════════════════════════════════════
def preprocess(frame, img_size):
    """BGR frame → normalized tensor (1,3,H,W)"""
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size))
    norm  = (resized.astype(np.float32) / 255.0 - MEAN) / STD
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0)
    return tensor

# ══════════════════════════════════════════
#  INFERENCE
# ══════════════════════════════════════════
@torch.no_grad()
def predict(model, frame, img_size, threshold, device):
    """
    Return:
      mask_full : (H, W) binary mask seukuran frame asli
      water_pct : % piksel air dari total frame
      top_y     : y piksel tertinggi area air (water level line)
    """
    tensor = preprocess(frame, img_size).to(device)
    pred   = model(tensor).squeeze().cpu().numpy()   # (H, W) probability

    # Resize mask ke ukuran frame asli
    H, W   = frame.shape[:2]
    mask_resized = cv2.resize(pred, (W, H))
    mask_bin     = (mask_resized > threshold).astype(np.uint8) * 255

    # Bersihkan noise kecil
    kernel   = np.ones((5,5), np.uint8)
    mask_bin = cv2.morphologyEx(mask_bin, cv2.MORPH_OPEN,  kernel)
    mask_bin = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, kernel)

    water_pct = (mask_bin > 0).sum() / (H * W) * 100

    # Cari garis air tertinggi (y paling kecil di area air)
    top_y = None
    rows  = np.any(mask_bin > 0, axis=1)
    if rows.any():
        top_y = int(np.argmax(rows))

    return mask_bin, water_pct, top_y

# ══════════════════════════════════════════
#  OVERLAY MASK
# ══════════════════════════════════════════
def overlay_mask(frame, mask, color_bgr=(255, 100, 0), alpha=0.4):
    """Tumpuk mask segmentasi ke frame dengan warna transparan."""
    overlay = frame.copy()
    overlay[mask > 0] = color_bgr
    return cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0)

# ══════════════════════════════════════════
#  DRAW UI
# ══════════════════════════════════════════
def draw_scale_bar(frame, pct, color):
    H, W = frame.shape[:2]
    bx, by, bh = W-55, int(H*0.05), int(H*0.90)
    cv2.rectangle(frame, (bx,by), (bx+30,by+bh), (20,20,20), -1)
    cv2.rectangle(frame, (bx,by), (bx+30,by+bh), (80,80,80), 1)
    fill = int(pct/100*bh)
    if fill > 0:
        cv2.rectangle(frame, (bx,by+bh-fill), (bx+30,by+bh), color, -1)
    for mark in range(0, 101, 10):
        my = by + bh - int(mark/100*bh)
        cv2.line(frame, (bx-5,my), (bx+30,my), (150,150,150), 1)
        cv2.putText(frame, f"{mark}%", (bx-44,my+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (180,180,180), 1)
    for batas, clr in [(BATAS_WASPADA,(0,200,255)),(BATAS_BAHAYA,(0,80,220)),(BATAS_DARURAT,(0,0,200))]:
        my = by + bh - int(batas/100*bh)
        cv2.line(frame, (bx-8,my), (bx+30,my), clr, 1)


def draw_panel(frame, pct, status, color, mute, fps):
    H, W = frame.shape[:2]
    cv2.rectangle(frame, (8,8), (320,210), (15,15,15), -1)
    cv2.rectangle(frame, (8,8), (320,210), color, 2)
    cv2.putText(frame, "SISTEM DETEKSI BANJIR",
                (16,34), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,255,255), 1)
    cv2.putText(frame, "U-Net CNN Segmentation",
                (16,54), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100,200,100), 1)
    cv2.putText(frame, "AREA AIR",
                (16,80), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (160,160,160), 1)
    cv2.putText(frame, f"{pct:.1f} %",
                (16,125), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0,220,255), 3)
    cv2.putText(frame, f"STATUS: {status}",
                (16,162), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
    cv2.putText(frame, datetime.now().strftime("%d/%m/%Y  %H:%M:%S"),
                (16,185), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120,120,120), 1)
    cv2.putText(frame, f"FPS: {fps:.1f}  {'[ MUTE ]' if mute else '[ ALARM ON ]'}",
                (16,202), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                (70,70,70) if mute else (0,255,180), 1)

    # Legenda
    leg_y = H - 105
    cv2.putText(frame, "STATUS AREA AIR:",
                (W-225,leg_y-14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160,160,160), 1)
    for lbl, clr, ket in [
        ("AMAN",    (0,200,  0), f"< {BATAS_WASPADA}%"),
        ("WASPADA", (0,200,255), f"{BATAS_WASPADA}-{BATAS_BAHAYA}%"),
        ("BAHAYA",  (0, 80,220), f"{BATAS_BAHAYA}-{BATAS_DARURAT}%"),
        ("DARURAT", (0,  0,200), f"> {BATAS_DARURAT}%"),
    ]:
        cv2.rectangle(frame, (W-225,leg_y-10), (W-213,leg_y+2), clr, -1)
        cv2.putText(frame, f"{lbl}: {ket}",
                    (W-207,leg_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200,200,200), 1)
        leg_y += 20

    cv2.putText(frame, "[M] Mute  [S] Screenshot  [Q] Keluar",
                (10,H-8), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (90,90,90), 1)

# ══════════════════════════════════════════
#  ROI — kotak deteksi yang bisa digeser
# ══════════════════════════════════════════
roi = {
    "x": 400, "y": 150, "w": 400, "h": 400,
    "dragging": False, "resizing": False,
    "drag_ox": 0, "drag_oy": 0,
}
HANDLE = 16   # ukuran handle resize (pojok kanan bawah)

def on_mouse_roi(event, x, y, flags, param):
    r = roi
    rx, ry, rw, rh = r["x"], r["y"], r["w"], r["h"]

    if event == cv2.EVENT_LBUTTONDOWN:
        # Cek apakah klik di handle resize (pojok kanan bawah)
        if abs(x - (rx+rw)) < HANDLE and abs(y - (ry+rh)) < HANDLE:
            r["resizing"] = True
        # Cek apakah klik di dalam kotak
        elif rx < x < rx+rw and ry < y < ry+rh:
            r["dragging"] = True
            r["drag_ox"]  = x - rx
            r["drag_oy"]  = y - ry

    elif event == cv2.EVENT_MOUSEMOVE:
        if r["dragging"]:
            r["x"] = max(0, x - r["drag_ox"])
            r["y"] = max(0, y - r["drag_oy"])
        elif r["resizing"]:
            r["w"] = max(100, x - r["x"])
            r["h"] = max(100, y - r["y"])

    elif event == cv2.EVENT_LBUTTONUP:
        r["dragging"] = False
        r["resizing"] = False


def draw_roi_box(frame, water_pct, color):
    rx, ry, rw, rh = roi["x"], roi["y"], roi["w"], roi["h"]
    H, W = frame.shape[:2]
    rx = min(rx, W - rw - 1)
    ry = min(ry, H - rh - 1)

    # Kotak utama
    cv2.rectangle(frame, (rx, ry), (rx+rw, ry+rh), color, 2)

    # Label zona
    cv2.putText(frame, "[ ZONA DETEKSI ]",
                (rx+6, ry-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Handle resize pojok kanan bawah
    cv2.rectangle(frame,
                  (rx+rw-HANDLE, ry+rh-HANDLE),
                  (rx+rw, ry+rh), (200,200,200), -1)
    cv2.putText(frame, "⇲", (rx+rw-HANDLE+2, ry+rh-2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 1)

    # Hint
    cv2.putText(frame, "Drag=geser | Pojok=resize",
                (rx+4, ry+rh+16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180,180,180), 1)


# ══════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════
def main():
    global alarm_running
    args   = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Device: {device}")

    # Load model
    model = UNet().to(device)
    ckpt  = torch.load(args.model, map_location=device)
    if isinstance(ckpt, dict) and 'model_state' in ckpt:
        model.load_state_dict(ckpt['model_state'])
        print(f"[INFO] Model loaded (epoch={ckpt.get('epoch','?')}, IoU={ckpt.get('iou',0):.4f})")
    else:
        model.load_state_dict(ckpt)
    model.eval()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("[ERROR] Kamera tidak ditemukan.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    win = "Flood Detection — U-Net CNN"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse_roi)

    prev_time = time.time()
    print("[INFO] Deteksi berjalan. Drag kotak ke area toples.")
    print("[INFO] Q=keluar, M=mute, S=screenshot")

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.03)
            continue

        H, W = frame.shape[:2]

        # ── Crop ROI ─────────────────────────────
        rx = max(0, min(roi["x"], W - roi["w"] - 1))
        ry = max(0, min(roi["y"], H - roi["h"] - 1))
        rw = min(roi["w"], W - rx)
        rh = min(roi["h"], H - ry)
        roi_crop = frame[ry:ry+rh, rx:rx+rw]

        # ── Inferensi hanya di ROI ────────────────
        mask_roi, water_pct, top_y_roi = predict(
            model, roi_crop, args.img_size, args.threshold, device
        )

        # Konversi top_y ke koordinat frame penuh
        top_y = (top_y_roi + ry) if top_y_roi is not None else None

        # Tempel mask overlay ke frame penuh (hanya area ROI)
        roi_overlay = roi_crop.copy()
        roi_overlay[mask_roi > 0] = (255, 120, 30)
        frame[ry:ry+rh, rx:rx+rw] = cv2.addWeighted(
            roi_overlay, 0.45, roi_crop, 0.55, 0
        )

        # Smoothing
        state["history"].append(water_pct)
        if len(state["history"]) > SMOOTH_N:
            state["history"].pop(0)
        smooth_pct = sum(state["history"]) / len(state["history"])

        status, color = get_status_color(smooth_pct)
        state["level"]  = smooth_pct
        state["status"] = status

        # ── Garis water level di dalam ROI ───────
        if top_y is not None:
            cv2.line(frame, (rx, top_y), (rx+rw, top_y), color, 2)
            cv2.putText(frame, f"WATER LEVEL  {smooth_pct:.1f}%",
                        (rx+8, top_y-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            pulse = int(time.time()*4) % 8
            cv2.circle(frame, (rx+rw-20, top_y), 5+pulse, color, 2)

        # ── Kotak ROI ────────────────────────────
        draw_roi_box(frame, smooth_pct, color)

        # ── FPS ──────────────────────────────────
        now  = time.time()
        fps  = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        draw_scale_bar(frame, smooth_pct, color)
        draw_panel(frame, smooth_pct, status, color, state["mute"], fps)

        cv2.imshow(win, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            state["mute"] = not state["mute"]
        elif key == ord('s'):
            fname = datetime.now().strftime("flood_unet_%Y%m%d_%H%M%S.png")
            cv2.imwrite(fname, frame)
            print(f"[INFO] Screenshot: {fname}")

    alarm_running = False
    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.quit()


if __name__ == '__main__':
    main()
