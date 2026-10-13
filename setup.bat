@echo off
:: =============================================================================
::  Document Scanner — setup.bat
::  Jalankan SEKALI untuk menyiapkan environment
::  Path proyek terdeteksi otomatis dari lokasi berkas ini (portabel).
:: =============================================================================
setlocal EnableDelayedExpansion

:: %~dp0 = folder tempat setup.bat ini berada, otomatis, dimana pun folder
:: dipindahkan/di-copy. Tanda "\" di akhir dihapus supaya tidak dobel.
set "PROJECT_DIR=%~dp0"
set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"

cd /d "%PROJECT_DIR%"
echo.
echo  ╔══════════════════════════════════════════════════════════════════╗
echo  ║   📄  Document Scanner — Setup Environment                      ║
echo  ║   📁  %PROJECT_DIR%
echo  ╚══════════════════════════════════════════════════════════════════╝
echo.

:: ── Cek Python ─────────────────────────────────────────────────────────────
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo  ❌  Python tidak ditemukan di sistem.
    echo      Install Python 3.9+ dari: https://python.org/downloads
    echo      Centang "Add Python to PATH" saat instalasi!
    pause
    exit /b 1
)
for /f "tokens=*" %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo  ✅  %PYVER% ditemukan.

:: ── Cek pip ────────────────────────────────────────────────────────────────
pip --version >nul 2>&1
if %errorlevel% neq 0 (
    echo  ❌  pip tidak ditemukan. Coba jalankan: python -m ensurepip
    pause
    exit /b 1
)
echo  ✅  pip ditemukan.

:: ── Buat virtual environment ───────────────────────────────────────────────
echo.
if not exist "%PROJECT_DIR%\venv\" (
    echo  📦  Membuat virtual environment di:
    echo      %PROJECT_DIR%\venv
    python -m venv "%PROJECT_DIR%\venv"
    if %errorlevel% neq 0 (
        echo  ❌  Gagal membuat virtual environment!
        pause
        exit /b 1
    )
    echo  ✅  Virtual environment berhasil dibuat.
) else (
    echo  📦  Virtual environment sudah ada, dilewati.
)

:: ── Aktivasi venv ──────────────────────────────────────────────────────────
echo.
echo  🔧  Mengaktifkan virtual environment...
call "%PROJECT_DIR%\venv\Scripts\activate.bat"

:: ── Upgrade pip dalam venv ─────────────────────────────────────────────────
echo.
echo  ⬆️   Upgrade pip...
python -m pip install --upgrade pip --quiet

:: ── Install dependensi ─────────────────────────────────────────────────────
echo.
echo  📥  Menginstall dependensi dari requirements.txt ...
echo      ^(EasyOCR + PyTorch bisa memakan waktu 5-15 menit tergantung koneksi^)
echo.
pip install -r "%PROJECT_DIR%\requirements.txt"
if %errorlevel% neq 0 (
    echo.
    echo  ⚠️  Ada error saat install. Coba jalankan ulang setup.bat
    pause
    exit /b 1
)

:: ── Cek folder weights ─────────────────────────────────────────────────────
if not exist "%PROJECT_DIR%\weights\" (
    mkdir "%PROJECT_DIR%\weights"
)
if exist "%PROJECT_DIR%\weights\document_unet.pth" (
    echo.
    echo  📁  Folder weights\ siap, document_unet.pth ditemukan.
) else (
    echo.
    echo  📁  Folder weights\ siap.
    echo      Letakkan 'document_unet.pth' di:
    echo      %PROJECT_DIR%\weights\document_unet.pth
)

:: ── Cek instalasi kritis ───────────────────────────────────────────────────
echo.
echo  🔍  Verifikasi instalasi...
python -c "import streamlit; print('  ✅ streamlit', streamlit.__version__)" 2>nul || echo  ❌ streamlit GAGAL
python -c "import easyocr;   print('  ✅ easyocr  ', easyocr.__version__)"   2>nul || echo  ❌ easyocr   GAGAL
python -c "import torch;     print('  ✅ torch    ', torch.__version__)"     2>nul || echo  ❌ torch     GAGAL
python -c "import cv2;       print('  ✅ opencv   ', cv2.__version__)"       2>nul || echo  ❌ opencv    GAGAL
python -c "import docx;      print('  ✅ python-docx OK')"                   2>nul || echo  ❌ docx      GAGAL

:: ── Selesai ────────────────────────────────────────────────────────────────
echo.
echo  ╔══════════════════════════════════════════════════════════════════╗
echo  ║  ✅  Setup SELESAI!                                              ║
echo  ║                                                                  ║
echo  ║  Untuk menjalankan aplikasi, klik 2x:                            ║
echo  ║      run.bat                                                     ║
echo  ║                                                                  ║
echo  ║  Atau manual (dari folder ini):                                  ║
echo  ║      venv\Scripts\activate                                       ║
echo  ║      streamlit run app.py                                        ║
echo  ╚══════════════════════════════════════════════════════════════════╝
echo.
pause
