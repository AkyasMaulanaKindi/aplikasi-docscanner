# DocScanner (Aplikasi Scanner)

Aplikasi pemindai dokumen fisik berbasis segmentasi semantik U-Net dan OCR yang dapat mengekspor hasil ke Microsoft Word (`.docx`). Paket ini memiliki dua implementasi:

1. **Android** (`app/`) — pemrosesan on-device menggunakan ONNX Runtime dan Google ML Kit.
2. **Desktop/Streamlit** (`app.py`) — berjalan di browser lokal menggunakan PyTorch, EasyOCR, dan `python-docx`.

## Isi paket ini

Paket `Aplikasi Docscanner` berisi source code dan konfigurasi yang diperlukan untuk repository GitHub:

- source Android di `app/`;
- source Streamlit di `app.py`;
- konfigurasi Android Gradle dan Gradle Wrapper;
- `requirements.txt` dan `dependencies.txt`;
- `templates.json` untuk gaya ekspor dokumen;
- `setup.bat` dan `run.bat` untuk Windows;
- source test Android.

## Berkas yang sengaja tidak disertakan

Berkas berikut tidak ada di paket ini agar aman untuk repository publik:

- `docscanner-release-key.jks` dan `PASSWORD.txt` — kunci serta password penandatanganan APK;
- draf skripsi atau dokumen pribadi;
- `release/app-release.apk` — APK hasil build;
- `app/src/main/assets/document_unet_640.onnx` — model Android berukuran besar;
- `weights/document_unet.pth` — model Streamlit berukuran besar.

Jangan memasukkan keystore, password, token, atau dokumen pribadi ke repository publik.

## Menjalankan versi Streamlit

1. Pastikan Python 3.9 atau lebih baru terpasang.
2. Jalankan `setup.bat` satu kali.
3. Jalankan `run.bat`.
4. Buka `http://localhost:8501` pada browser.

Untuk segmentasi penuh, salin `document_unet.pth` ke folder `weights/`. Tanpa file tersebut, aplikasi dapat menggunakan fallback sesuai kode aplikasinya.

## Menjalankan versi Android

Buka folder proyek ini di Android Studio, tunggu Gradle Sync selesai, lalu jalankan modul `app`.

Untuk menjalankan segmentasi saat aplikasi digunakan, salin `document_unet_640.onnx` ke:

```text
app/src/main/assets/document_unet_640.onnx
```

Model besar sebaiknya dikelola menggunakan Git LFS atau disimpan di tempat distribusi terpisah. Keystore untuk menandatangani APK harus tetap disimpan secara privat.

## Upload ke GitHub

Upload **isi folder hasil ekstraksi** ini ke repository GitHub, bukan ZIP proyek lama yang mungkin berisi file rahasia. File `.gitignore` di root sudah menandai file rahasia, file build, dan model besar agar tidak ikut ter-commit.

Contoh perintah Git dari folder ini:

```powershell
git init
git add .
git status
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/USERNAME/NAMA-REPOSITORY.git
git push -u origin main
```

Ganti `USERNAME/NAMA-REPOSITORY` dengan repository Anda. Periksa hasil `git status` sebelum melakukan commit.

APK yang sudah dibangun sebaiknya diunggah sebagai GitHub Release asset, bukan sebagai file biasa di repository.

## Struktur utama

```text
app/                         Source Android
app.py                       Aplikasi Streamlit
build.gradle.kts             Konfigurasi Gradle root
requirements.txt             Dependency Python
dependencies.txt             Dependency Android
gradle/                      Gradle Wrapper dan versi library
templates.json               Template ekspor DOCX
setup.bat / run.bat          Skrip Windows
```

Paket ini belum menetapkan lisensi open-source. Tambahkan lisensi yang sesuai sebelum repository dipublikasikan.
