@echo off
:: =============================================================================
::  Document Scanner — run.bat
::  Klik 2x untuk menjalankan aplikasi Streamlit
::  Path proyek terdeteksi otomatis dari lokasi berkas ini (portabel).
:: =============================================================================
setlocal EnableDelayedExpansion

:: %~dp0 = folder tempat run.bat ini berada, otomatis, dimana pun folder
:: dipindahkan/di-copy. Tanda "\" di akhir dihapus supaya tidak dobel.
set "PROJECT_DIR=%~dp0"
set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"
set "VENV_ACTIVATE=%PROJECT_DIR%\venv\Scripts\activate.bat"
set "APP_FILE=%PROJECT_DIR%\app.py"

:: ── Cek virtual environment ────────────────────────────────────────────────
if not exist "%VENV_ACTIVATE%" (
    echo.
    echo  ❌  Virtual environment belum ada.
    echo      Jalankan setup.bat terlebih dahulu!
    pause
    exit /b 1
)

:: ── Pindah ke direktori proyek ─────────────────────────────────────────────
cd /d "%PROJECT_DIR%"

:: ── Aktifkan venv ──────────────────────────────────────────────────────────
call "%VENV_ACTIVATE%"

:: ── Bersihkan proses lama di port 8501 (sisa sesi sebelumnya yang tidak ──
::    tertutup rapi, mis. CMD ditutup via tombol X bukan Ctrl+C) ───────────
for /f "tokens=5" %%P in ('netstat -ano ^| findstr :8501 ^| findstr LISTENING 2^>nul') do (
    echo  🧹  Menutup proses lama yang masih nyangkut di port 8501 ^(PID %%P^)...
    taskkill /F /PID %%P >nul 2>&1
    timeout /t 1 >nul
)

echo.
echo  🚀  Menjalankan Document Scanner...
echo      Folder proyek : %PROJECT_DIR%
echo      Buka browser di: http://localhost:8501
echo      Tekan Ctrl+C untuk menghentikan dengan benar ^(JANGAN klik X^).
echo.

:: --server.headless true -> Streamlit TIDAK buka browser sendiri secara
:: otomatis, supaya tidak dobel dengan perintah "start" di bawah ini.
start "" http://localhost:8501
streamlit run "%APP_FILE%" --server.port 8501 --server.headless true

pause
