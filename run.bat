@echo off
title Flood Detection System
echo ================================
echo   FLOOD DETECTION - U-Net CNN
echo ================================
echo.

call conda activate flood_env
cd /d C:\Users\aryap\Downloads\flood_unet\flood_unet
set KMP_DUPLICATE_LIB_OK=TRUE

echo [INFO] Menjalankan sistem deteksi banjir...
echo [INFO] Tekan Q di jendela kamera untuk keluar
echo.

python detect.py --model checkpoints/best_model.pth --threshold 0.3

echo.
echo [INFO] Program selesai.
pause
