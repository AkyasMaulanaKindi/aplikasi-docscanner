"""
================================================================================
  DOCUMENT SCANNER — Pemindai Dokumen Fisik ke Digital
  Teknologi : U-Net (Semantic Segmentation, 11 class) + EasyOCR
  UI        : Streamlit
================================================================================
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image, ImageOps

try:
    from spellchecker import SpellChecker as _SpellChecker
    _SPELLCHECKER_AVAILABLE = True
except ImportError:
    _SpellChecker = None
    _SPELLCHECKER_AVAILABLE = False
import io, os, json, re, warnings
from typing import List, Tuple, Optional, Dict
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F

from docx import Document as DocxDocument
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Document Scanner",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
#  CUSTOM CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
    .app-title {
        text-align: center; font-size: 2.2rem; font-weight: 800;
        color: #0d3b6e; letter-spacing: -0.5px; margin-bottom: 0;
    }
    .app-subtitle {
        text-align: center; color: #6b7a8d; font-size: 0.92rem;
        margin-top: 4px; margin-bottom: 0;
    }
    div[data-testid="column"] .stButton > button {
        border-radius: 10px; font-weight: 700; font-size: 1rem;
        padding: 0.55rem 1rem; transition: all 0.2s;
    }
    .welcome-card {
        background: linear-gradient(135deg, #e8f4fd 0%, #f0f7ff 100%);
        border: 2px dashed #4a90d9; border-radius: 14px;
        padding: 2.5rem; text-align: center; margin-top: 1rem;
    }
    .welcome-card h3 { color: #0d3b6e; font-size: 1.4rem; }
    .welcome-card p  { color: #555; font-size: 0.95rem; }
    .badge-ok  { background:#d4edda; color:#155724; border-radius:20px; padding:3px 10px; font-size:0.8rem; font-weight:600; }
    .badge-warn{ background:#fff3cd; color:#856404; border-radius:20px; padding:3px 10px; font-size:0.8rem; font-weight:600; }
    .badge-gpu { background:#cce5ff; color:#004085; border-radius:20px; padding:3px 10px; font-size:0.8rem; font-weight:600; }
    .legend { font-size:0.8rem; color:#555; line-height:1.8; }
    .legend .dot { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:4px; vertical-align:middle; }
    .block-card {
        border:1px solid #e3e8ee; border-radius:8px; padding:8px 10px;
        margin-bottom:6px; background:#fafcff;
    }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  CLASS DEFINITIONS — HARUS SAMA PERSIS dengan training/classes.py
# ══════════════════════════════════════════════════════════════════════════════
CLASS_NAMES = [
    "background",  # 0
    "Caption",      # 1
    "Gambar",       # 2
    "Hallaman",     # 3
    "Heading1",     # 4
    "Heading2",     # 5
    "Kode",         # 6
    "Paragraf",     # 7
    "Point",        # 8
    "Rumus",        # 9
    "Tabel",        # 10
]

CLASS_COLORS = {
    0:  (30,  30,  30),
    1:  (255, 20,  147),
    2:  (255, 140, 0),
    3:  (255, 215, 0),
    4:  (148, 0,   211),
    5:  (220, 20,  60),
    6:  (139, 69,  19),
    7:  (0,   200, 100),
    8:  (0,   191, 255),
    9:  (255, 255, 0),
    10: (0,   0,   255),
}

# Pengelompokan class untuk dispatch pemrosesan
TEXT_CLASSES  = {"Heading1", "Heading2", "Paragraf", "Point", "Caption", "Hallaman"}
CODE_CLASSES  = {"Kode"}
IMAGE_CLASSES = {"Gambar", "Rumus"}
TABLE_CLASSES = {"Tabel"}

TYPE_OPTIONS = [c for c in CLASS_NAMES if c != "background"]


# ══════════════════════════════════════════════════════════════════════════════
#  U-NET ARCHITECTURE  (identik dengan training/model.py)
# ══════════════════════════════════════════════════════════════════════════════
class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """U-Net untuk Document Semantic Segmentation — 11 class (lihat CLASS_NAMES)."""
    def __init__(self, in_ch: int = 3, n_classes: int = 11,
                 features: List[int] = [64, 128, 256, 512]):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.enc = nn.ModuleList()
        ch = in_ch
        for f in features:
            self.enc.append(_DoubleConv(ch, f))
            ch = f
        self.bottleneck = _DoubleConv(features[-1], features[-1] * 2)
        self.ups  = nn.ModuleList()
        self.decs = nn.ModuleList()
        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(f * 2, f, 2, stride=2))
            self.decs.append(_DoubleConv(f * 2, f))
        self.out = nn.Conv2d(features[0], n_classes, 1)

    def forward(self, x):
        skips = []
        for down in self.enc:
            x = down(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        skips = skips[::-1]
        for i, (up, dec) in enumerate(zip(self.ups, self.decs)):
            x = up(x)
            s = skips[i]
            if x.shape != s.shape:
                x = F.interpolate(x, size=s.shape[2:])
            x = dec(torch.cat([s, x], dim=1))
        return self.out(x)


# ══════════════════════════════════════════════════════════════════════════════
#  TABLE EXTRACTOR — deteksi grid & bangun tabel Word otomatis
# ══════════════════════════════════════════════════════════════════════════════
class TableExtractor:
    """Mendeteksi struktur baris/kolom sebuah tabel dari gambar, lalu memetakan
    hasil OCR ke tiap sel untuk membangun docx Table asli (bukan gambar)."""

    MIN_LINES_REQUIRED = 3  # minimal garis horizontal & vertikal masing-masing
    # (3, bukan 2 — mengurangi false-positive grid dari pola baris teks biasa)

    @staticmethod
    def detect_grid(table_img: np.ndarray) -> Tuple[Optional[list], Optional[list]]:
        """Return (row_boundaries, col_boundaries) piksel lokal, atau (None,None)
        jika grid tidak cukup jelas terdeteksi."""
        if table_img is None or table_img.size == 0:
            return None, None

        gray = cv2.cvtColor(table_img, cv2.COLOR_BGR2GRAY) if table_img.ndim == 3 else table_img
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 15, 10)
        h, w = gray.shape
        line_len_h = max(w // 15, 10)
        line_len_v = max(h // 15, 10)
        horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (line_len_h, 1))
        vert_k  = cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_len_v))
        # CLOSING dgn kernel garis: menyambung garis tabel yg putus-putus/pudar
        # (dilation lalu erosion sepanjang arah garis) sebelum diisolasi.
        close_h = cv2.getStructuringElement(cv2.MORPH_RECT, (max(line_len_h // 2, 5), 1))
        close_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(line_len_v // 2, 5)))
        # kernel penebalan TEGAK LURUS arah garis -> puncak proyeksi lebih kuat
        thick_h = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))   # garis mendatar ditebalkan ke atas-bawah
        thick_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))   # garis tegak ditebalkan ke kiri-kanan

        # Garis mendatar: sambung (close) -> isolasi (open) -> tebalkan (dilate)
        horiz = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, close_h)
        horiz = cv2.morphologyEx(horiz, cv2.MORPH_OPEN, horiz_k)
        horiz = cv2.dilate(horiz, thick_h)
        # Garis tegak: sambung -> isolasi -> tebalkan
        vert = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, close_v)
        vert = cv2.morphologyEx(vert, cv2.MORPH_OPEN, vert_k)
        vert = cv2.dilate(vert, thick_v)

        row_lines = TableExtractor._find_line_positions(horiz.sum(axis=1), min_gap=h * 0.02)
        col_lines = TableExtractor._find_line_positions(vert.sum(axis=0),  min_gap=w * 0.02)

        if len(row_lines) < TableExtractor.MIN_LINES_REQUIRED or \
           len(col_lines) < TableExtractor.MIN_LINES_REQUIRED:
            return None, None

        if row_lines[0] > 5:    row_lines = [0] + row_lines
        if row_lines[-1] < h-5: row_lines = row_lines + [h]
        if col_lines[0] > 5:    col_lines = [0] + col_lines
        if col_lines[-1] < w-5: col_lines = col_lines + [w]

        if len(row_lines) < 2 or len(col_lines) < 2:
            return None, None
        return row_lines, col_lines

    @staticmethod
    def _find_line_positions(profile: np.ndarray, min_gap: float) -> list:
        if profile.max() == 0:
            return []
        threshold = profile.max() * 0.3
        positions = np.where(profile > threshold)[0]
        if len(positions) == 0:
            return []
        groups, cur = [], [positions[0]]
        for p in positions[1:]:
            if p - cur[-1] <= max(min_gap, 3):
                cur.append(p)
            else:
                groups.append(int(np.mean(cur)))
                cur = [p]
        groups.append(int(np.mean(cur)))
        return groups

    @staticmethod
    def _locate_index(pos: float, boundaries: list) -> Optional[int]:
        for i in range(len(boundaries) - 1):
            if boundaries[i] <= pos < boundaries[i + 1]:
                return i
        return None

    @staticmethod
    def grid_from_ocr(table_rgb: np.ndarray, reader):
        """Fallback ketika garis tabel TIDAK terdeteksi: estimasi batas baris &
        kolom dari posisi kata hasil OCR. Mengembalikan (row_lines, col_lines,
        alasan). Hasil bisa kurang rapi, tapi tetap menghasilkan tabel asli."""
        if reader is None:
            return None, None, "OCR nonaktif (aktifkan OCR di sidebar)"
        if table_rgb is None or table_rgb.size == 0:
            return None, None, "crop tabel kosong"
        h, w = table_rgb.shape[:2]
        try:
            raw = reader.readtext(table_rgb)
        except Exception as e:
            return None, None, f"OCR error: {e}"
        boxes = []
        for bbox, text, conf in raw:
            if not str(text).strip():
                continue
            xs = [p[0] for p in bbox]; ys = [p[1] for p in bbox]
            boxes.append((min(xs), min(ys), max(xs), max(ys),
                          (sum(ys) / 4.0), (sum(xs) / 4.0)))
        if len(boxes) < 4:
            return None, None, f"OCR hanya menemukan {len(boxes)} kata di area tabel"
        med_h = float(np.median([b[3] - b[1] for b in boxes])) or (h * 0.05)

        # --- baris: cari PITA TEKS horizontal (band cakupan tinggi) ---
        # Tiap baris tabel = pita berisi teks; antar-baris = cakupan rendah.
        # Lebih andal utk tabel rapat dibanding ambang berbasis tinggi huruf.
        coverY = np.zeros(h, dtype=np.int32)
        for b in boxes:
            y0 = max(0, int(b[1])); y1 = min(h, int(b[3]))
            if y1 > y0:
                coverY[y0:y1] += 1
        thrY = max(1, int(coverY.max() * 0.12))
        bandY = coverY > thrY
        row_runs, i = [], 0
        while i < h:
            if bandY[i]:
                j = i
                while j < h and bandY[j]:
                    j += 1
                row_runs.append((i, j))
                i = j
            else:
                i += 1
        # fallback: jika pita gagal, kelompokkan dari posisi-y dgn ambang kecil
        if len(row_runs) < 2:
            boxes_y = sorted(boxes, key=lambda b: b[4])
            row_tol = max(med_h * 0.35, h * 0.008)
            grp, cur = [], [boxes_y[0]]
            for b in boxes_y[1:]:
                if b[4] - cur[-1][4] <= row_tol:
                    cur.append(b)
                else:
                    grp.append(cur); cur = [b]
            grp.append(cur)
            row_runs = [(int(min(bb[1] for bb in g)), int(max(bb[3] for bb in g))) for g in grp]
        row_lines = [0]
        for k in range(len(row_runs) - 1):
            row_lines.append(int((row_runs[k][1] + row_runs[k + 1][0]) / 2))
        row_lines.append(h)

        # --- kolom: cari CELAH VERTIKAL (band dgn sedikit teks) sbg batas kolom ---
        # Hitung berapa kata yang menutupi tiap posisi-x. Pusat kolom = cakupan
        # tinggi; antar-kolom = cakupan rendah -> itulah pemisah kolom.
        cover = np.zeros(w, dtype=np.int32)
        for b in boxes:
            x0 = max(0, int(b[0])); x1 = min(w, int(b[2]))
            if x1 > x0:
                cover[x0:x1] += 1
        thr = max(1, int(cover.max() * 0.15))
        low = cover <= thr
        gaps, i = [], 0
        while i < w:
            if low[i]:
                j = i
                while j < w and low[j]:
                    j += 1
                if i > w * 0.04 and j < w * 0.96:      # abaikan margin tepi
                    gaps.append((i, j, j - i))
                i = j
            else:
                i += 1
        min_gap_w = max(med_h * 1.2, w * 0.03)
        big = sorted((g for g in gaps if g[2] >= min_gap_w),
                     key=lambda g: g[2], reverse=True)[:11]
        col_splits = sorted(int((g[0] + g[1]) / 2) for g in big)
        col_lines = [0] + col_splits + [w]

        n_rows, n_cols = len(row_lines) - 1, len(col_lines) - 1
        if n_rows < 2 or n_cols < 2 or n_rows > 60 or n_cols > 12:
            return None, None, f"estimasi tidak masuk akal (baris={n_rows}, kolom={n_cols})"

        return row_lines, col_lines, f"OK via OCR {n_rows}x{n_cols}"

    # Ambang celah (gap) minimal untuk memisahkan baris/kolom, relatif terhadap
    # ukuran tabel. Naikkan bila terlalu banyak baris/kolom; turunkan bila tergabung.
    ROW_GAP_FRAC = 0.010   # celah vertikal minimal (× tinggi tabel) -> baris baru
    COL_GAP_FRAC = 0.030   # celah horizontal minimal (× lebar tabel) -> kolom baru

    @staticmethod
    def _bands_from_profile(profile: np.ndarray, length: int,
                            on_frac: float, min_gap: float, min_band: float) -> list:
        """Dari profil tinta 1-D, kembalikan daftar pita (start,end) berisi teks.
        ATURAN GAP: dua pita hanya dipisah bila celah kosong di antaranya >= min_gap;
        celah lebih kecil dianggap masih satu pita (tidak bikin baris/kolom baru)."""
        if profile.max() <= 0:
            return []
        on = profile > (profile.max() * on_frac)
        runs, i = [], 0
        while i < length:
            if on[i]:
                j = i
                while j < length and on[j]:
                    j += 1
                runs.append([i, j]); i = j
            else:
                i += 1
        if not runs:
            return []
        # gabungkan pita yg celahnya < min_gap (tidak cukup -> bukan pemisah)
        merged = [runs[0]]
        for r in runs[1:]:
            if r[0] - merged[-1][1] < min_gap:
                merged[-1][1] = r[1]
            else:
                merged.append(r)
        # buang pita terlalu tipis (mis. sisa garis tabel), simpan jika cuma itu
        thick = [m for m in merged if (m[1] - m[0]) >= min_band]
        return thick if thick else merged

    @staticmethod
    def table_rows_text(table_rgb, table_gray, reader):
        """Membaca tabel sebagai TEKS PER BARIS: tiap baris tabel menjadi satu
        baris teks (isi kolom kiri & kanan tetap di baris yang sama, dipisah TAB).
        Mengembalikan list baris teks, atau None bila gagal (agar caller pakai
        cara cadangan)."""
        if reader is None or table_gray is None or table_gray.size == 0:
            return None
        h, w = table_gray.shape[:2]
        bw = cv2.adaptiveThreshold(table_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 15, 10)
        # (1) cari batas baris dari GARIS mendatar (kalau ada, paling akurat)
        lh = max(w // 15, 10)
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (lh, 1))
        ch = cv2.getStructuringElement(cv2.MORPH_RECT, (max(lh // 2, 5), 1))
        H = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, ch)
        H = cv2.morphologyEx(H, cv2.MORPH_OPEN, hk)
        H = cv2.dilate(H, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
        seps = TableExtractor._find_line_positions(H.sum(axis=1), min_gap=h * 0.02)
        row_lines = None
        if seps and len(seps) >= 3:
            row_lines = sorted(set([0] + [int(s) for s in seps] + [h]))
        # (2) kalau garis kurang, pakai pita teks (proyeksi tinta)
        if not row_lines or len(row_lines) < 3:
            bands = TableExtractor._bands_from_profile(
                bw.sum(axis=1).astype(float), h, 0.08, max(3.0, h * 0.012), h * 0.008)
            if len(bands) >= 2:
                row_lines = [0] + [int((bands[k][1] + bands[k + 1][0]) / 2)
                                   for k in range(len(bands) - 1)] + [h]
        if not row_lines or len(row_lines) < 3:
            return None  # biar caller pakai extract_text_lines biasa

        # (3) OCR tiap strip baris, urut kiri->kanan, sisip TAB pada celah besar
        lines = []
        pad = 2
        for r in range(len(row_lines) - 1):
            y0 = max(0, row_lines[r] - pad); y1 = min(h, row_lines[r + 1] + pad)
            if y1 - y0 < 8:
                continue
            strip = table_rgb[y0:y1, :]
            try:
                raw = reader.readtext(strip)
            except Exception:
                raw = []
            toks = []
            for bbox, txt, conf in raw:
                if not str(txt).strip():
                    continue
                xs = [p[0] for p in bbox]
                toks.append((min(xs), max(xs), str(txt).strip()))
            if not toks:
                continue
            toks.sort(key=lambda t: t[0])
            line = toks[0][2]
            for k in range(1, len(toks)):
                gap = toks[k][0] - toks[k - 1][1]
                line += ("\t" if gap > w * 0.08 else " ") + toks[k][2]
            lines.append(line)
        return lines if lines else None

    @staticmethod
    def grid_from_text_morphology(table_gray: np.ndarray):
        """Deteksi sel dari TEKS-nya (tanpa perlu garis tabel):
        1) morfologi 'smear' horizontal -> tiap deret karakter dalam satu sel
           menyatu jadi satu blob solid (penyambung sengaja lebih kecil dari
           jarak antar-kolom, agar antar-kolom TIDAK ikut menyatu);
        2) connected components -> tiap blob = teks satu sel;
        3) kelompokkan blob jadi BARIS (rentang-Y yang sama) dan KOLOM
           (rentang/celah-X). Mengembalikan (row_lines, col_lines, alasan)."""
        if table_gray is None or table_gray.size == 0:
            return None, None, "crop tabel kosong"
        h, w = table_gray.shape[:2]
        bw = cv2.adaptiveThreshold(table_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 15, 10)
        # 'smear' horizontal: sambung karakter dalam satu sel jadi satu blob.
        # Lebar penyambung < perkiraan jarak antar-kolom (3% lebar) agar kolom
        # yang berbeda tidak ikut tergabung.
        smear_w = max(int(w * 0.030), 8)
        ksm = cv2.getStructuringElement(cv2.MORPH_RECT, (smear_w, 1))
        smear = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, ksm)
        # satukan ascender/descender tipis dalam satu baris
        smear = cv2.morphologyEx(smear, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))

        n, _, stats, _ = cv2.connectedComponentsWithStats(smear, connectivity=8)
        blobs = []
        for i in range(1, n):
            x, y, bw_, bh_, area = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                                    stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT],
                                    stats[i, cv2.CC_STAT_AREA])
            if area < h * w * 0.0005:
                continue                      # bintik kecil
            if bw_ < w * 0.01 or bh_ < h * 0.004:
                continue
            # buang blob yg mirip GARIS tabel (sangat lebar tapi sangat tipis)
            if bw_ > w * 0.80 and bh_ < max(4, h * 0.012):
                continue
            blobs.append((x, y, x + bw_, y + bh_))
        if len(blobs) < 2:
            return None, None, f"morfologi: blob teks hanya {len(blobs)}"

        med_h = float(np.median([b[3] - b[1] for b in blobs]))

        # --- BARIS: kelompokkan blob yang RENTANG-Y-nya sama (saling tumpang tindih) ---
        blobs.sort(key=lambda b: (b[1] + b[3]) / 2.0)
        rows = []
        for b in blobs:
            cy = (b[1] + b[3]) / 2.0
            placed = False
            for row in rows:
                ry0 = min(bb[1] for bb in row); ry1 = max(bb[3] for bb in row)
                if (ry0 - med_h * 0.4) <= cy <= (ry1 + med_h * 0.4):
                    row.append(b); placed = True; break
            if not placed:
                rows.append([b])
        row_runs = sorted((min(bb[1] for bb in r), max(bb[3] for bb in r)) for r in rows)
        row_lines = [0] + [int((row_runs[k][1] + row_runs[k + 1][0]) / 2)
                           for k in range(len(row_runs) - 1)] + [h]

        # --- KOLOM: cari celah-X kosong (band tanpa blob) sbg batas kolom ---
        cover = np.zeros(w, dtype=np.int32)
        for b in blobs:
            cover[max(0, b[0]):min(w, b[2])] += 1
        thr = max(1, int(cover.max() * 0.15))
        low = cover <= thr
        gaps, i = [], 0
        while i < w:
            if low[i]:
                j = i
                while j < w and low[j]:
                    j += 1
                if i > w * 0.04 and j < w * 0.96:
                    gaps.append((i, j, j - i))
                i = j
            else:
                i += 1
        min_gap_w = max(med_h * 1.2, w * 0.03)
        big = sorted((g for g in gaps if g[2] >= min_gap_w), key=lambda g: g[2], reverse=True)[:11]
        col_lines = [0] + sorted(int((g[0] + g[1]) / 2) for g in big) + [w]

        n_rows, n_cols = len(row_lines) - 1, len(col_lines) - 1
        if n_rows < 2 or n_cols < 2 or n_rows > 80 or n_cols > 12:
            return None, None, f"morfologi tidak masuk akal (baris={n_rows}, kolom={n_cols})"
        return row_lines, col_lines, f"OK via morfologi {n_rows}x{n_cols}"

    @staticmethod
    def detect_grid_projection(table_gray: np.ndarray):
        """Deteksi baris & kolom dari PROYEKSI TINTA + aturan ambang celah.
        Garis tabel panjang dibuang dulu agar celah antar-baris benar-benar
        kosong. Mengembalikan (row_lines, col_lines, alasan)."""
        if table_gray is None or table_gray.size == 0:
            return None, None, "crop tabel kosong"
        h, w = table_gray.shape[:2]
        bw = cv2.adaptiveThreshold(table_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 15, 10)
        # buang GARIS panjang (horizontal & vertikal) supaya tidak menutup celah
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 3, 15), 1))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(h // 3, 15)))
        hlines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk)
        vlines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk)
        text = cv2.subtract(bw, cv2.bitwise_or(hlines, vlines))
        text = cv2.medianBlur(text, 3)            # rapikan noise kecil

        rowp = text.sum(axis=1).astype(float)     # tinta TEKS per baris-y
        colp = text.sum(axis=0).astype(float)     # tinta TEKS per kolom-x

        min_gap_row = max(3.0, h * TableExtractor.ROW_GAP_FRAC)
        min_gap_col = max(8.0, w * TableExtractor.COL_GAP_FRAC)
        row_bands = TableExtractor._bands_from_profile(rowp, h, 0.06, min_gap_row, h * 0.006)
        col_bands = TableExtractor._bands_from_profile(colp, w, 0.05, min_gap_col, w * 0.01)

        def _lines(bands, length):
            if len(bands) < 1:
                return None
            lines = [0]
            for k in range(len(bands) - 1):
                lines.append(int((bands[k][1] + bands[k + 1][0]) / 2))
            lines.append(length)
            return lines

        row_lines = _lines(row_bands, h)
        col_lines = _lines(col_bands, w)
        if not row_lines or not col_lines:
            return None, None, "proyeksi gagal menemukan pita"
        n_rows, n_cols = len(row_lines) - 1, len(col_lines) - 1
        if n_rows < 2 or n_cols < 2 or n_rows > 80 or n_cols > 12:
            return None, None, f"proyeksi tidak masuk akal (baris={n_rows}, kolom={n_cols})"
        return row_lines, col_lines, f"OK via proyeksi {n_rows}x{n_cols}"

    @staticmethod
    def ocr_cells(table_rgb: np.ndarray, row_lines: list, col_lines: list,
                   reader) -> Tuple[list, int, int]:
        """OCR TIAP SEL secara terpisah (potong tiap sel lalu baca), agar teks
        tidak bocor antar-sel."""
        n_rows, n_cols = len(row_lines) - 1, len(col_lines) - 1
        cells = [["" for _ in range(n_cols)] for _ in range(n_rows)]
        if reader is None or table_rgb is None or table_rgb.size == 0:
            return cells, n_rows, n_cols
        H, W = table_rgb.shape[:2]
        pad = 2
        for r in range(n_rows):
            y0 = max(0, int(row_lines[r]) - pad); y1 = min(H, int(row_lines[r + 1]) + pad)
            for c in range(n_cols):
                x0 = max(0, int(col_lines[c]) - pad); x1 = min(W, int(col_lines[c + 1]) + pad)
                if (x1 - x0) < 8 or (y1 - y0) < 8:
                    continue
                crop = table_rgb[y0:y1, x0:x1]
                try:
                    parts = reader.readtext(crop, detail=0, paragraph=True)
                except Exception:
                    parts = []
                cells[r][c] = " ".join(p.strip() for p in parts if p and str(p).strip()).strip()
        return cells, n_rows, n_cols


# ══════════════════════════════════════════════════════════════════════════════
#  DOCUMENT IMAGE PROCESSOR
# ══════════════════════════════════════════════════════════════════════════════
class DocumentProcessor:
    """Pipeline: koreksi perspektif → segmentasi U-Net → enhancement → ekstrak blok."""

    WEIGHTS_PATH = "weights/document_unet.pth"
    INPUT_SIZE = 640   # HARUS sama dengan --img_size saat training

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[UNet] = None
        self.model_ready = False
        self.load_error: Optional[str] = None
        self._init_model()

    def _init_model(self):
        self.model = UNet(n_classes=len(CLASS_NAMES)).to(self.device)
        if not os.path.exists(self.WEIGHTS_PATH):
            self.model_ready = False
            self.load_error = f"File bobot tidak ditemukan: {self.WEIGHTS_PATH}"
            return
        try:
            try:
                # PyTorch >= 2.6 default weights_only=True. State_dict (tensor saja)
                # aman dimuat dengan mode ini.
                state = torch.load(self.WEIGHTS_PATH, map_location=self.device,
                                   weights_only=True)
            except TypeError:
                # PyTorch lama tidak mengenal argumen weights_only
                state = torch.load(self.WEIGHTS_PATH, map_location=self.device)
            self.model.load_state_dict(state)
            self.model.eval()
            self.model_ready = True
            self.load_error = None
        except Exception as e:
            print(f"⚠️  Gagal load weights: {e}")
            self.model_ready = False
            self.load_error = str(e)

    # ── pipeline utama ──────────────────────────────────────────────────────
    def run(self, bgr_image: np.ndarray, ocr_reader=None) -> dict:
        corners = self._find_document_corners(bgr_image)
        corrected = self._maybe_warp(bgr_image, corners)

        # Koreksi otomatis jika hasil masih terputar 90/180/270°
        # (penting untuk foto yang sangat miring saat pengambilan)
        corrected = self._auto_orient(corrected, ocr_reader)

        seg_mask = (self._unet_segment(corrected) if self.model_ready
                    else self._opencv_fallback_segment(corrected))

        # Bersihkan noise piksel kecil (mis. salah klasifikasi tepi/background)
        # sebelum divisualisasikan maupun diekstrak jadi blok
        seg_mask = self._clean_mask(seg_mask)

        # Crop ke area konten dokumen saja — setelah mask bersih, bounding
        # box piksel non-background PERSIS sama dengan area halaman berisi
        # tulisan, sehingga semua sisa background meja/lantai terbuang.
        corrected, seg_mask = self._crop_to_content(corrected, seg_mask)

        enhanced = self._enhance(corrected)
        seg_vis  = self._colorise_mask(seg_mask, corrected)

        return dict(corrected=corrected, enhanced=enhanced,
                    seg_mask=seg_mask, seg_vis=seg_vis)

    def _clean_mask(self, mask: np.ndarray, open_kernel: int = 3,
                     edge_margin_ratio: float = 0.015,
                     min_area_ratio: float = 0.00015) -> np.ndarray:
        """Bersihkan noise piksel kecil per-class dari mask mentah U-Net
        (mis. bintik salah klasifikasi di tepi gambar akibat background
        meja/lantai) sebelum divisualisasikan atau diekstrak jadi blok."""
        h, w = mask.shape
        min_area = max(int(h * w * min_area_ratio), 60)
        edge_margin = max(int(min(h, w) * edge_margin_ratio), 4)
        cleaned = np.zeros_like(mask)

        for class_id in range(1, len(CLASS_NAMES)):
            binary = (mask == class_id).astype(np.uint8) * 255
            if binary.sum() == 0:
                continue
            if open_kernel > 0:
                ko = cv2.getStructuringElement(cv2.MORPH_RECT, (open_kernel, open_kernel))
                binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, ko)

            n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            for i in range(1, n):
                area = stats[i, cv2.CC_STAT_AREA]
                x = stats[i, cv2.CC_STAT_LEFT]; y = stats[i, cv2.CC_STAT_TOP]
                bw_ = stats[i, cv2.CC_STAT_WIDTH]; bh_ = stats[i, cv2.CC_STAT_HEIGHT]
                touches_edge = (x <= edge_margin or y <= edge_margin or
                                (x + bw_) >= w - edge_margin or (y + bh_) >= h - edge_margin)
                is_tiny = area < min_area * 4
                # Strip memanjang menempel tepi (mis. sisa background
                # tersapu masuk karena crop kurang rapat) -- areanya bisa
                # saja "tidak kecil" total, tapi bentuknya sangat tidak
                # wajar utk konten dokumen (sangat lebar tapi pipih, atau
                # sangat tinggi tapi sempit).
                is_edge_strip = touches_edge and (
                    (bw_ > w * 0.5 and bh_ < h * 0.08) or
                    (bh_ > h * 0.5 and bw_ < w * 0.08)
                )
                if area < min_area or (touches_edge and is_tiny) or is_edge_strip:
                    continue
                cleaned[labels == i] = class_id
        return cleaned

    @staticmethod
    def _crop_to_content(corrected: np.ndarray, seg_mask: np.ndarray,
                          pad_ratio: float = 0.04, min_pad: int = 20,
                          keep_ratio: float = 0.15, col_overlap: float = 0.4) -> tuple:
        """Crop ke 4 sisi dengan ACUAN UTAMA = area TULISAN yang terdeteksi.
        Batas crop ditarik ke kotak teks, BUKAN ke bercak non-teks (mis. blob
        'Gambar' oranye) yang melayang di atas/margin — sehingga ruang kosong &
        noise di atas Heading1 ikut terbuang, tapi Heading1 sendiri aman.

        Cara kerja:
          1. Sambung blok konten berdekatan via dilatasi -> cluster-cluster.
             bbox/luas tiap cluster dihitung dari piksel KONTEN ASLI, dan tiap
             cluster ditandai apakah dominan TEKS (TEXT_CLASSES) atau bukan.
          2. ACUAN (anchor) dibangun HANYA dari cluster TEKS: cluster teks
             terbesar + cluster teks lain yang sejajar kolomnya (mis. Heading1
             di atas badan). Inilah yang menentukan batas crop.
          3. Cluster NON-teks (Gambar/Tabel/dll) hanya ikut bila (a) besar
             (>= keep_ratio dari cluster terbesar), ATAU (b) tumpang tindih
             dengan kotak teks (gambar/tabel yang memang menyatu dengan
             dokumen). Bercak non-teks yang jauh di atas/margin diabaikan.
          4. Mask juga dibersihkan dari piksel di luar cluster yang dipertahankan.

        Jika tidak ada teks sama sekali terdeteksi, fungsi jatuh ke mode lama
        (cluster terbesar + yang sejajar kolom).

        pad_ratio  : padding relatif thd dimensi konten (0.04 = 4%)
        min_pad    : padding minimum piksel
        keep_ratio : ambang ukuran cluster (relatif thd terbesar)
        col_overlap: ambang overlap horizontal (relatif thd lebar cluster) agar
                     sebuah cluster teks dianggap "sejajar kolom"."""
        h, w = seg_mask.shape
        content = (seg_mask > 0).astype(np.uint8)
        if content.sum() == 0:
            return corrected, seg_mask   # fallback: mask kosong, kembalikan utuh

        # 1. Dilatasi untuk menyatukan baris/blok teks berdekatan jadi cluster
        kx = max(int(w * 0.04), 15)
        ky = max(int(h * 0.04), 15)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
        merged = cv2.dilate(content, kernel)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
        if n <= 1:
            return corrected, seg_mask

        # info per cluster dari piksel KONTEN ASLI: bbox, luas, dominan-teks?
        comp = {}
        for lbl in range(1, n):
            region = (labels == lbl) & (content > 0)
            ys, xs = np.where(region)
            if len(xs) == 0:
                continue
            vals = seg_mask[ys, xs]
            classes, counts = np.unique(vals, return_counts=True)
            dom = int(classes[int(np.argmax(counts))])
            is_text = (0 <= dom < len(CLASS_NAMES)) and (CLASS_NAMES[dom] in TEXT_CLASSES)
            comp[lbl] = {"area": int(len(xs)), "is_text": is_text,
                         "x0": int(xs.min()), "x1": int(xs.max()),
                         "y0": int(ys.min()), "y1": int(ys.max())}
        if not comp:
            return corrected, seg_mask

        largest_area = max(c["area"] for c in comp.values())

        def aligned_to(c, ref):
            iw = max(c["x1"] - c["x0"], 1)
            ov = max(0, min(c["x1"], ref["x1"]) - max(c["x0"], ref["x0"]))
            return (ov / iw) >= col_overlap

        text_comp = {l: c for l, c in comp.items() if c["is_text"]}

        if text_comp:
            # 2. Anchor dari cluster TEKS: terbesar + yang sejajar kolomnya
            main_lbl = max(text_comp, key=lambda k: text_comp[k]["area"])
            m = text_comp[main_lbl]
            keep_labels = [lbl for lbl, c in text_comp.items()
                           if c["area"] >= largest_area * keep_ratio or aligned_to(c, m)]
            ax0 = min(comp[l]["x0"] for l in keep_labels)
            ax1 = max(comp[l]["x1"] for l in keep_labels)
            ay0 = min(comp[l]["y0"] for l in keep_labels)
            ay1 = max(comp[l]["y1"] for l in keep_labels)

            # 3. Non-teks hanya ikut bila besar ATAU menempel kotak teks
            for lbl, c in comp.items():
                if lbl in keep_labels:
                    continue
                big = c["area"] >= largest_area * keep_ratio
                ovx = max(0, min(c["x1"], ax1) - max(c["x0"], ax0))
                ovy = max(0, min(c["y1"], ay1) - max(c["y0"], ay0))
                if big or (ovx > 0 and ovy > 0):
                    keep_labels.append(lbl)
        else:
            # Tidak ada teks -> mode lama (cluster terbesar + sejajar kolom)
            main_lbl = max(comp, key=lambda k: comp[k]["area"])
            m = comp[main_lbl]
            keep_labels = [lbl for lbl, c in comp.items()
                           if c["area"] >= largest_area * keep_ratio or aligned_to(c, m)]

        keep_region = np.isin(labels, keep_labels)

        # 4. Bersihkan mask dari piksel di luar cluster yang dipertahankan
        seg_clean = seg_mask.copy()
        seg_clean[~keep_region] = 0

        ys, xs = np.where(seg_clean > 0)
        if len(ys) == 0:
            return corrected, seg_mask
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())

        pad_y = max(min_pad, int((y1 - y0) * pad_ratio))
        pad_x = max(min_pad, int((x1 - x0) * pad_ratio))

        cy0 = max(0, y0 - pad_y)
        cy1 = min(h, y1 + pad_y)
        cx0 = max(0, x0 - pad_x)
        cx1 = min(w, x1 + pad_x)

        # Keamanan: crop minimal 100px di tiap dimensi
        if (cy1 - cy0) < 100 or (cx1 - cx0) < 100:
            return corrected, seg_mask

        return (corrected[cy0:cy1, cx0:cx1].copy(),
                seg_clean[cy0:cy1, cx0:cx1].copy())

    def extract_blocks(self, mask: np.ndarray, corrected_bgr: np.ndarray,
                        enhanced_rgb: np.ndarray, pad: int = 6,
                        close_kernel: int = 7, open_kernel: int = 3,
                        edge_margin_ratio: float = 0.015) -> List[dict]:
        """Pisahkan mask menjadi blok-blok individual per class (connected
        components), urut berdasarkan posisi baca (atas→bawah, kiri→kanan).

        - open_kernel: morphological opening untuk membuang noise piksel
          kecil (mis. salah klasifikasi tepi/background) sebelum deteksi.
        - edge_margin_ratio: blok yang SANGAT KECIL dan menempel persis di
          tepi gambar (umumnya noise, bukan konten asli) ikut dibuang.
          Konten asli yang besar meski dekat tepi tetap dipertahankan."""
        h, w = mask.shape
        min_area = max(int(h * w * 0.00015), 60)
        edge_margin = max(int(min(h, w) * edge_margin_ratio), 4)
        blocks = []
        block_id = 0

        for class_id in range(1, len(CLASS_NAMES)):  # skip 0 = background
            class_name = CLASS_NAMES[class_id]
            binary = (mask == class_id).astype(np.uint8) * 255
            if binary.sum() == 0:
                continue

            if open_kernel > 0:
                ko = cv2.getStructuringElement(cv2.MORPH_RECT, (open_kernel, open_kernel))
                binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, ko)
            if close_kernel > 0:
                kc = cv2.getStructuringElement(cv2.MORPH_RECT, (close_kernel, close_kernel))
                binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kc)

            n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            for i in range(1, n):
                area = stats[i, cv2.CC_STAT_AREA]
                if area < min_area:
                    continue
                x = stats[i, cv2.CC_STAT_LEFT]; y = stats[i, cv2.CC_STAT_TOP]
                bw_ = stats[i, cv2.CC_STAT_WIDTH]; bh_ = stats[i, cv2.CC_STAT_HEIGHT]

                # Buang noise kecil yang menempel persis di tepi gambar,
                # serta strip memanjang menempel tepi (sisa background
                # akibat crop kurang rapat — lebar/tinggi ekstrem dibanding
                # dimensi lain, bukan bentuk wajar konten dokumen)
                touches_edge = (x <= edge_margin or y <= edge_margin or
                                (x + bw_) >= w - edge_margin or (y + bh_) >= h - edge_margin)
                is_tiny = area < min_area * 4
                is_edge_strip = touches_edge and (
                    (bw_ > w * 0.5 and bh_ < h * 0.08) or
                    (bh_ > h * 0.5 and bw_ < w * 0.08)
                )
                if (touches_edge and is_tiny) or is_edge_strip:
                    continue

                x0, y0 = max(x - pad, 0), max(y - pad, 0)
                x1, y1 = min(x + bw_ + pad, w), min(y + bh_ + pad, h)

                block_id += 1
                blocks.append({
                    "id": block_id,
                    "class_id": class_id,
                    "class_name": class_name,
                    "bbox": (int(x0), int(y0), int(x1), int(y1)),
                    "crop_corrected": corrected_bgr[y0:y1, x0:x1].copy(),
                    "crop_enhanced": enhanced_rgb[y0:y1, x0:x1].copy(),
                    "keep": True,
                })

        blocks.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))

        # Gabungkan fragmen Heading2 yang berada di baris sama (mis. nomor
        # heading "2.2.1" dan judulnya terdeteksi sebagai 2 komponen terpisah)
        blocks = self._merge_same_line_fragments(
            blocks, corrected_bgr, enhanced_rgb, class_name="Heading2")

        # Gabungkan baris-baris Heading1 yang BERURUTAN (mis. "BAB I" di baris
        # atas dan "PENDAHULUAN" di baris bawah) menjadi satu blok multi-baris
        blocks = self._merge_stacked_heading1(blocks, corrected_bgr, enhanced_rgb)

        # Buang blok KECIL yang tumpang tindih (hampir sepenuhnya berada DI
        # DALAM) blok class lain yang jauh lebih besar -- biasanya noise
        # segmentasi (mis. "pulau" kecil Point/Tabel di tengah Paragraf
        # besar), bukan konten terpisah yang sungguhan.
        blocks = self._suppress_contained_fragments(blocks)

        # Penomoran ulang id agar selalu unik & berurutan setelah proses
        # merge/suppress di atas (mencegah id ganda dipakai sbg key widget).
        for new_id, b in enumerate(blocks, start=1):
            b["id"] = new_id

        return blocks

    @staticmethod
    def _suppress_contained_fragments(blocks: List[dict], containment_ratio: float = 0.8,
                                       size_ratio: float = 0.35) -> List[dict]:
        """Buang blok KECIL yang HAMPIR SEPENUHNYA berada di DALAM blok class
        lain yang jauh lebih besar (mis. pulau kecil 'Point'/'Tabel' yang
        ternyata bagian dari satu 'Paragraf' besar, akibat ketidakpastian
        model di area tersebut). Blok besar/dominan akan otomatis mencakup
        teks tsb lewat OCR pada crop-nya sendiri, jadi blok kecil yang
        tumpang tindih ini aman dibuang tanpa kehilangan informasi.

        - containment_ratio: minimal seberapa besar (%) area blok kecil
          yang harus berada di dalam blok besar untuk dianggap "tertelan".
        - size_ratio: blok kecil harus berukuran di bawah rasio ini
          dibanding blok besar agar dianggap "kecil" (bukan dua blok besar
          yang kebetulan sedikit tumpang tindih di tepi)."""
        def area(b):
            x0, y0, x1, y1 = b["bbox"]
            return max(0, x1 - x0) * max(0, y1 - y0)

        def overlap_area(b1, b2):
            x0 = max(b1["bbox"][0], b2["bbox"][0])
            y0 = max(b1["bbox"][1], b2["bbox"][1])
            x1 = min(b1["bbox"][2], b2["bbox"][2])
            y1 = min(b1["bbox"][3], b2["bbox"][3])
            return max(0, x1 - x0) * max(0, y1 - y0)

        n = len(blocks)
        areas = [area(b) for b in blocks]
        drop = [False] * n

        for bi in range(n):
            if areas[bi] == 0:
                continue
            for ai in range(n):
                if ai == bi or areas[ai] <= areas[bi]:
                    continue
                ov = overlap_area(blocks[bi], blocks[ai])
                if (ov / areas[bi] >= containment_ratio and
                        areas[bi] <= areas[ai] * size_ratio):
                    drop[bi] = True
                    break

        return [b for i, b in enumerate(blocks) if not drop[i]]

    def _merge_stacked_heading1(self, blocks: List[dict], corrected_bgr: np.ndarray,
                                 enhanced_rgb: np.ndarray, max_gap_ratio: float = 1.2,
                                 pad: int = 6) -> List[dict]:
        """Gabungkan baris-baris Heading1 yang berurutan TANPA blok class lain
        di antaranya (mis. 'BAB I' lalu 'PENDAHULUAN' di baris berikutnya)
        menjadi SATU blok Heading1 multi-baris. Teksnya nanti akan dirender
        sebagai 1 paragraf dengan line-break (Shift+Enter), bukan paragraf
        terpisah — lihat OCRProcessor.process_blocks & DocumentExporter._h1."""
        if len(blocks) < 2:
            return blocks
        blocks = sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
        h, w = corrected_bgr.shape[:2]

        result = []
        i = 0
        while i < len(blocks):
            b = blocks[i]
            if b["class_name"] != "Heading1":
                result.append(b)
                i += 1
                continue

            group = [b]
            gx0, gy0, gx1, gy1 = b["bbox"]
            j = i + 1
            while j < len(blocks) and blocks[j]["class_name"] == "Heading1":
                nb = blocks[j]
                nx0, ny0, nx1, ny1 = nb["bbox"]
                cur_h = gy1 - gy0
                gap = ny0 - gy1
                if gap <= max(cur_h, 10) * max_gap_ratio:
                    group.append(nb)
                    gx0, gy0 = min(gx0, nx0), min(gy0, ny0)
                    gx1, gy1 = max(gx1, nx1), max(gy1, ny1)
                    j += 1
                else:
                    break

            if len(group) == 1:
                result.append(b)
            else:
                x0, y0 = max(gx0 - pad, 0), max(gy0 - pad, 0)
                x1, y1 = min(gx1 + pad, w), min(gy1 + pad, h)
                merged = dict(group[0])
                merged["bbox"] = (int(x0), int(y0), int(x1), int(y1))
                merged["crop_corrected"] = corrected_bgr[y0:y1, x0:x1].copy()
                merged["crop_enhanced"] = enhanced_rgb[y0:y1, x0:x1].copy()
                result.append(merged)
            i = j

        return result

    def _merge_same_line_fragments(self, blocks: List[dict], corrected_bgr: np.ndarray,
                                    enhanced_rgb: np.ndarray, class_name: str,
                                    pad: int = 6) -> List[dict]:
        """Gabungkan blok-blok dari satu `class_name` yang berada pada baris
        yang sama (overlap vertikal signifikan) menjadi satu blok utuh.
        Mengatasi kasus nomor heading & judul heading yang ter-segmentasi
        sebagai 2 komponen terpisah akibat celah piksel tipis di antaranya.
        Blok di baris/section lain TIDAK ikut tergabung."""
        target_idx = [i for i, b in enumerate(blocks) if b["class_name"] == class_name]
        if len(target_idx) < 2:
            return blocks

        target = [blocks[i] for i in target_idx]
        target.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))

        groups, used = [], [False] * len(target)
        for i, b in enumerate(target):
            if used[i]:
                continue
            group = [b]
            used[i] = True
            gx0, gy0, gx1, gy1 = b["bbox"]
            changed = True
            while changed:
                changed = False
                for j, c in enumerate(target):
                    if used[j]:
                        continue
                    cx0, cy0, cx1, cy1 = c["bbox"]
                    overlap = min(gy1, cy1) - max(gy0, cy0)
                    min_h = min(gy1 - gy0, cy1 - cy0)
                    if min_h > 0 and overlap / min_h > 0.5:
                        group.append(c)
                        used[j] = True
                        gx0 = min(gx0, cx0); gy0 = min(gy0, cy0)
                        gx1 = max(gx1, cx1); gy1 = max(gy1, cy1)
                        changed = True
            groups.append((group, (gx0, gy0, gx1, gy1)))

        h, w = corrected_bgr.shape[:2]
        new_blocks = [blocks[i] for i in range(len(blocks)) if i not in target_idx]

        for group, (gx0, gy0, gx1, gy1) in groups:
            if len(group) == 1:
                new_blocks.append(group[0])
                continue
            x0, y0 = max(gx0 - pad, 0), max(gy0 - pad, 0)
            x1, y1 = min(gx1 + pad, w), min(gy1 + pad, h)
            merged_block = dict(group[0])
            merged_block["bbox"] = (int(x0), int(y0), int(x1), int(y1))
            merged_block["crop_corrected"] = corrected_bgr[y0:y1, x0:x1].copy()
            merged_block["crop_enhanced"]  = enhanced_rgb[y0:y1, x0:x1].copy()
            new_blocks.append(merged_block)

        new_blocks.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
        return new_blocks

    # ── internals ────────────────────────────────────────────────────────────
    def _find_document_corners(self, img: np.ndarray) -> Optional[np.ndarray]:
        corners = self._corners_via_canny(img)
        if corners is not None:
            return corners
        # Fallback untuk background terang/rendah-kontras (mis. meja marmer)
        # di mana tepi kertas tidak cukup tegas terdeteksi oleh Canny
        return self._corners_via_threshold(img)

    @staticmethod
    def _corners_via_canny(img: np.ndarray) -> Optional[np.ndarray]:
        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur  = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))

        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        largest = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(largest) < 0.2 * img.shape[0] * img.shape[1]:
            return None
        peri = cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, 0.02 * peri, True)
        return approx.reshape(-1, 2) if len(approx) == 4 else None

    @staticmethod
    def _corners_via_threshold(img: np.ndarray) -> Optional[np.ndarray]:
        """Deteksi kertas via thresholding kecerahan + largest bright blob.
        Lebih tahan untuk background terang bertekstur (marmer/granit) yang
        kontrasnya kurang tegas untuk Canny edge detection."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)

        cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        largest = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(largest) < 0.15 * img.shape[0] * img.shape[1]:
            return None
        rect = cv2.minAreaRect(largest)
        box = cv2.boxPoints(rect)
        return box.astype(np.float32)

    def _maybe_warp(self, img: np.ndarray, corners: Optional[np.ndarray]) -> np.ndarray:
        """Hanya luruskan (warp) bila foto MEMANG miring. Bila 4 sudut yang
        terdeteksi sudah mendekati persegi & sejajar sumbu (foto sudah lurus),
        lewati warp agar gambar tidak malah ditarik jadi miring/terdistorsi."""
        if corners is None:
            return img.copy()
        try:
            import math
            pts = corners.astype(np.float32).reshape(-1, 2)
            if pts.shape[0] != 4:
                return self._warp_perspective(img, corners)
            s = pts.sum(axis=1); d = np.diff(pts, axis=1).ravel()
            tl = pts[np.argmin(s)]; br = pts[np.argmax(s)]
            tr = pts[np.argmin(d)]; bl = pts[np.argmax(d)]

            def dev_h(p, q):   # simpangan sudut tepi thd horizontal (derajat)
                a = abs(math.degrees(math.atan2(q[1]-p[1], q[0]-p[0])))
                return min(a, abs(180 - a))

            def dev_v(p, q):   # simpangan thd vertikal
                a = abs(math.degrees(math.atan2(q[0]-p[0], q[1]-p[1])))
                return min(a, abs(180 - a))

            tilt = max(dev_h(tl, tr), dev_h(bl, br), dev_v(tl, bl), dev_v(tr, br))
            tw = np.linalg.norm(tr - tl); bw = np.linalg.norm(br - bl)
            lh = np.linalg.norm(bl - tl); rh = np.linalg.norm(br - tr)
            wr = abs(tw - bw) / max(tw, bw, 1.0)   # ketaksamaan lebar atas-bawah
            hr = abs(lh - rh) / max(lh, rh, 1.0)   # ketaksamaan tinggi kiri-kanan
            # foto dianggap "sudah lurus" -> tak perlu warp
            if tilt <= 4.0 and wr <= 0.06 and hr <= 0.06:
                return img.copy()
            return self._warp_perspective(img, corners)
        except Exception:
            return self._warp_perspective(img, corners)

    def _warp_perspective(self, img: np.ndarray, pts: np.ndarray) -> np.ndarray:
        pts = pts.astype(np.float32)
        s, diff = pts.sum(axis=1), np.diff(pts, axis=1)
        ordered = np.array([
            pts[np.argmin(s)], pts[np.argmin(diff)],
            pts[np.argmax(s)], pts[np.argmax(diff)],
        ], dtype=np.float32)
        tl, tr, br, bl = ordered
        W = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
        H = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))
        dst = np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(ordered, dst)
        return cv2.warpPerspective(img, M, (W, H))

    # ── koreksi orientasi otomatis (0/90/180/270°) ──────────────────────────
    def _auto_orient(self, bgr_image: np.ndarray, ocr_reader=None) -> np.ndarray:
        """
        Foto yang sangat miring saat diambil bisa membuat hasil koreksi
        perspektif terputar 90/180/270° dari yang seharusnya (heuristik
        urutan sudut bisa keliru pada kemiringan ekstrem). Method ini
        mendeteksi & memperbaikinya secara otomatis sebelum masuk ke U-Net.

        Tahap 1 (cepat, tanpa OCR): tentukan keluarga rotasi — apakah teks
        terbaca mendatar (0/180°) atau tegak/miring 90° (90/270°) —
        berdasarkan pola proyeksi piksel horizontal (ciri khas baris teks).

        Tahap 2 (pakai OCR jika reader tersedia): disambiguasi antara dua
        kandidat dalam satu keluarga (mis. 0° vs 180°, atau 90° vs 270°)
        menggunakan confidence EasyOCR pada sampel kecil — kandidat dengan
        teks paling banyak & paling yakin terbaca dianggap orientasi benar.
        """
        family_angle, _, _ = self._orientation_family_scores(bgr_image)
        candidate_a = self._rotate(bgr_image, family_angle)
        candidate_b = self._rotate(bgr_image, family_angle + 180)

        if ocr_reader is None:
            return candidate_a  # tanpa OCR, tidak bisa disambiguasi 180°

        conf_a = self._sample_ocr_confidence(candidate_a, ocr_reader)
        conf_b = self._sample_ocr_confidence(candidate_b, ocr_reader)
        return candidate_a if conf_a >= conf_b else candidate_b

    @staticmethod
    def _orientation_family_scores(bgr_image: np.ndarray, max_dim: int = 600,
                                    center_ratio: float = 0.6):
        """Bandingkan skor pola garis horizontal pada 0° vs 90°, kembalikan
        keluarga rotasi (0 atau 90) yang paling mungkin benar + skornya.

        Hanya menganalisis area TENGAH gambar (center_ratio) — bila masih
        ada banyak background tersisa di tepi (mis. corner-detection tidak
        sempurna crop rapat ke kertas), tekstur background seperti meja
        kayu bergrain atau marmer bisa mengecoh heuristik garis-horizontal
        ini dan memicu rotasi yang salah pada foto yang sebenarnya SUDAH
        tegak lurus. Fokus ke tengah membuatnya jauh lebih tahan terhadap
        gangguan background semacam itu."""
        h, w = bgr_image.shape[:2]
        cx0 = int(w * (1 - center_ratio) / 2)
        cy0 = int(h * (1 - center_ratio) / 2)
        cx1 = w - cx0
        cy1 = h - cy0
        center_crop = bgr_image[cy0:cy1, cx0:cx1]
        if center_crop.size == 0:
            center_crop = bgr_image

        ch, cw = center_crop.shape[:2]
        scale = max_dim / max(ch, cw)
        small = cv2.resize(center_crop, (int(cw*scale), int(ch*scale))) if scale < 1 else center_crop
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        def line_score(g):
            _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            row_sums = bw.sum(axis=1).astype(np.float64)
            return row_sums.std() / (row_sums.mean() + 1e-6) if row_sums.mean() > 0 else 0.0

        score_0  = line_score(gray)
        score_90 = line_score(cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE))
        family = 0 if score_0 >= score_90 else 90
        return family, score_0, score_90

    @staticmethod
    def _rotate(img: np.ndarray, angle: int) -> np.ndarray:
        angle = angle % 360
        if angle == 0:   return img
        if angle == 90:  return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        if angle == 180: return cv2.rotate(img, cv2.ROTATE_180)
        if angle == 270: return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return img

    @staticmethod
    def _sample_ocr_confidence(bgr_image: np.ndarray, reader, max_dim: int = 500) -> float:
        """Skor total confidence OCR pada versi kecil gambar — dipakai
        untuk membandingkan dua kandidat orientasi (yang benar akan
        menghasilkan jauh lebih banyak teks dengan confidence lebih tinggi)."""
        h, w = bgr_image.shape[:2]
        scale = max_dim / max(h, w)
        small = cv2.resize(bgr_image, (int(w*scale), int(h*scale))) if scale < 1 else bgr_image
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        try:
            results = reader.readtext(rgb)
        except Exception:
            return 0.0
        if not results:
            return 0.0
        return float(sum(r[2] for r in results))

    def _unet_segment(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Letterbox: tempel gambar ke kanvas PERSEGI berlatar putih, supaya rasio
        # teks tidak termampat saat diperkecil ke 640 (menyamai gambar DocLayNet
        # yang persegi saat training). Tanpa ini, foto potret jadi gepeng dan
        # model gagal mengenali teks (semua tertebak satu kelas).
        s = max(h, w)
        top, left = (s - h) // 2, (s - w) // 2
        square = np.full((s, s, 3), 255, dtype=np.uint8)
        square[top:top + h, left:left + w] = rgb

        t = torch.from_numpy(square).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        t = F.interpolate(t.to(self.device), (self.INPUT_SIZE, self.INPUT_SIZE),
                          mode="bilinear", align_corners=False)  # SAMA dgn training
        with torch.no_grad():
            logits = self.model(t)
        pred = logits.argmax(1).squeeze(0).cpu().numpy().astype(np.uint8)

        # Kembalikan ke ukuran persegi, lalu buang bantalan -> ukuran asli (h x w)
        pred_sq = cv2.resize(pred, (s, s), interpolation=cv2.INTER_NEAREST)
        return pred_sq[top:top + h, left:left + w]

    def _opencv_fallback_segment(self, img: np.ndarray) -> np.ndarray:
        """Fallback sederhana jika weights belum ada — semua teks dianggap Paragraf."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask = np.zeros_like(gray, dtype=np.uint8)
        mask[bw > 0] = CLASS_NAMES.index("Paragraf")
        return mask

    def _enhance(self, img: np.ndarray) -> np.ndarray:
        # Penajaman LEMBUT (unsharp mask), bukan kernel pusat-9 yang keras.
        # Kernel keras memperkuat noise/JPEG pada foto -> bentuk huruf rusak
        # (e->c, a->n) sehingga OCR kacau. Versi ini hanya menaikkan kontras
        # tepi secukupnya tanpa merusak goresan huruf.
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        denoised = cv2.fastNlMeansDenoising(gray, h=7, templateWindowSize=7, searchWindowSize=21)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        eq = clahe.apply(denoised)
        blur = cv2.GaussianBlur(eq, (0, 0), 1.0)
        sharp = cv2.addWeighted(eq, 1.4, blur, -0.4, 0)   # unsharp mask lembut
        return cv2.cvtColor(sharp, cv2.COLOR_GRAY2RGB)

    @staticmethod
    def _colorise_mask(mask: np.ndarray, base: np.ndarray) -> np.ndarray:
        vis = cv2.cvtColor(base, cv2.COLOR_BGR2RGB).copy().astype(np.float32)
        overlay = np.zeros_like(vis)
        for cls_id, color in CLASS_COLORS.items():
            overlay[mask == cls_id] = color
        return cv2.addWeighted(vis, 0.55, overlay, 0.45, 0).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════════════════
#  OCR PROCESSOR — membaca teks PER BLOK (bukan whole-page lagi)
# ══════════════════════════════════════════════════════════════════════════════
class OCRProcessor:
    def __init__(self, langs: List[str] = ["id", "en"]):
        self.reader = None
        try:
            import easyocr
            self.reader = easyocr.Reader(langs, gpu=torch.cuda.is_available(), verbose=False)
        except Exception as e:
            st.error(f"EasyOCR init error: {e}")

    @staticmethod
    def _prep_for_ocr(crop_rgb: np.ndarray, target_w: int = 1600) -> np.ndarray:
        """Pra-pemrosesan RINGAN untuk crop teks sebelum OCR:
        - perbesar (upscale) bila crop kecil, karena EasyOCR butuh huruf
          ~30-40px; crop dari foto 1 halaman penuh biasanya terlalu kecil;
        - kontras lokal lembut (CLAHE clip kecil) tanpa penajaman keras /
          binerisasi (keduanya merusak bentuk huruf pada foto)."""
        try:
            if crop_rgb is None or crop_rgb.size == 0:
                return crop_rgb
            h, w = crop_rgb.shape[:2]
            if h == 0 or w == 0:
                return crop_rgb
            if w < target_w:
                scale = min(target_w / w, 4.0)
                crop_rgb = cv2.resize(crop_rgb, (int(w * scale), int(h * scale)),
                                      interpolation=cv2.INTER_CUBIC)
            gray = (cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
                    if crop_rgb.ndim == 3 else crop_rgb)
            clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        except Exception:
            return crop_rgb

    def extract_text_lines(self, crop_rgb: np.ndarray) -> List[str]:
        """OCR satu crop, kembalikan list baris teks (urut atas→bawah)."""
        if self.reader is None or crop_rgb is None or crop_rgb.size == 0:
            return []
        crop_rgb = self._prep_for_ocr(crop_rgb)   # upscale + kontras ringan
        try:
            raw = self.reader.readtext(crop_rgb)
        except Exception:
            return []

        items = []
        for bbox, text, conf in raw:
            if not text.strip():
                continue
            xs = [p[0] for p in bbox]; ys = [p[1] for p in bbox]
            items.append({"text": text.strip(), "cy": sum(ys)/4,
                          "cx": min(xs), "h": max(ys)-min(ys)})
        if not items:
            return []

        items.sort(key=lambda r: r["cy"])
        lines, cur = [], [items[0]]
        for it in items[1:]:
            avg_h = (it["h"] + cur[-1]["h"]) / 2 or 10
            if abs(it["cy"] - cur[-1]["cy"]) < avg_h * 0.6:
                cur.append(it)
            else:
                lines.append(cur)
                cur = [it]
        lines.append(cur)

        return [" ".join(r["text"] for r in sorted(line, key=lambda r: r["cx"]))
                for line in lines]

    @staticmethod
    def _order_corners(pts: np.ndarray) -> np.ndarray:
        """Urutkan 4 titik: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah."""
        pts = pts.reshape(4, 2).astype("float32")
        s = pts.sum(axis=1); d = np.diff(pts, axis=1).ravel()
        return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                         pts[np.argmax(s)], pts[np.argmax(d)]], dtype="float32")

    @staticmethod
    def _deskew_table(crop_rgb: np.ndarray) -> np.ndarray:
        """Luruskan crop tabel: cari 4 sudut bingkai tabel (kontur segiempat
        terbesar) lalu koreksi perspektif. Bila 4 sudut tidak terdeteksi
        meyakinkan -> kembalikan crop apa adanya (aman, tidak merusak)."""
        try:
            if crop_rgb is None or crop_rgb.size == 0:
                return crop_rgb
            h, w = crop_rgb.shape[:2]
            area_img = h * w
            gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY) if crop_rgb.ndim == 3 else crop_rgb
            g = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(g, 40, 120)
            # tebalkan tepi agar bingkai tabel menyambung
            edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
            cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                return crop_rgb
            best = None
            for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
                area = cv2.contourArea(c)
                if area < area_img * 0.35:          # bingkai harus cukup besar
                    continue
                peri = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.02 * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    best = approx; break
            if best is None:
                return crop_rgb                      # gagal -> apa adanya
            quad = TableExtractor._order_corners(best)
            (tl, tr, br, bl) = quad
            # JANGAN warp bila bingkai sudah mendekati persegi & sejajar sumbu
            # (tabel sudah lurus) -> warp justru mendistorsi huruf & merusak OCR.
            import math
            def dev_h(p, q):
                a = abs(math.degrees(math.atan2(q[1]-p[1], q[0]-p[0])))
                return min(a, abs(180 - a))
            def dev_v(p, q):
                a = abs(math.degrees(math.atan2(q[0]-p[0], q[1]-p[1])))
                return min(a, abs(180 - a))
            tilt = max(dev_h(tl, tr), dev_h(bl, br), dev_v(tl, bl), dev_v(tr, br))
            tw = np.linalg.norm(tr - tl); bw = np.linalg.norm(br - bl)
            lh = np.linalg.norm(bl - tl); rh = np.linalg.norm(br - tr)
            wr = abs(tw - bw) / max(tw, bw, 1.0)
            hr = abs(lh - rh) / max(lh, rh, 1.0)
            if tilt <= 4.0 and wr <= 0.06 and hr <= 0.06:
                return crop_rgb                      # sudah lurus -> apa adanya
            wA = np.linalg.norm(br - bl); wB = np.linalg.norm(tr - tl)
            hA = np.linalg.norm(tr - br); hB = np.linalg.norm(tl - bl)
            W = int(max(wA, wB)); H = int(max(hA, hB))
            if W < 20 or H < 20:
                return crop_rgb
            dst = np.array([[0, 0], [W-1, 0], [W-1, H-1], [0, H-1]], dtype="float32")
            M = cv2.getPerspectiveTransform(quad, dst)
            warped = cv2.warpPerspective(crop_rgb, M, (W, H))
            return warped
        except Exception:
            return crop_rgb

    @staticmethod
    def _sharpen_for_table(crop_rgb: np.ndarray, mode: str = "lengkap") -> np.ndarray:
        """Pra-pemrosesan crop tabel sebelum OCR, dengan 3 mode:
        - 'asli'    : tanpa pra-pemrosesan (crop apa adanya);
        - 'upscale' : hanya perbesar (upscale) tanpa CLAHE/unsharp;
        - 'lengkap' : upscale + kontras lembut (CLAHE) + penajaman (unsharp).
        TANPA binerisasi (threshold keras merusak bentuk huruf pada foto)."""
        try:
            if mode == "asli":
                return crop_rgb
            img = crop_rgb
            h, w = img.shape[:2]
            if h == 0 or w == 0:
                return crop_rgb
            target_w = 1400
            if w < target_w:
                scale = min(target_w / w, 3.0)
                img = cv2.resize(img, (int(w*scale), int(h*scale)),
                                 interpolation=cv2.INTER_CUBIC)
            if mode == "upscale":
                return img                       # cukup perbesar saja
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
            # kontras lokal lembut (clip kecil) + sedikit pertajam
            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
            gray = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)   # unsharp mask
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        except Exception:
            return crop_rgb

    def table_to_rows(self, crop_rgb: np.ndarray, table_prep: str = "lengkap") -> List[list]:
        """Baca area tabel menjadi baris-baris berkolom (mis. [["Percobaan 1","13.39%"], ...]).
        Cara: deteksi batas kolom dari celah-X, proses TIAP KOLOM terpisah
        (urut atas->bawah), lalu pasangkan sel-sel yang sebaris (rentang-Y sama).
        Lebih stabil daripada mengelompokkan baris 2D sekaligus."""
        if self.reader is None or crop_rgb is None or crop_rgb.size == 0:
            return []
        deskewed = self._deskew_table(crop_rgb)   # luruskan 4 sudut tabel dulu
        ocr_img = self._sharpen_for_table(deskewed, table_prep)
        try:
            raw = self.reader.readtext(ocr_img)
        except Exception:
            return []
        w = ocr_img.shape[1]
        items = []
        for bbox, text, conf in raw:
            if not str(text).strip():
                continue
            xs = [p[0] for p in bbox]; ys = [p[1] for p in bbox]
            items.append({"text": str(text).strip(), "cx": (min(xs)+max(xs))/2,
                          "cy": sum(ys)/4, "x0": min(xs), "x1": max(xs),
                          "y0": min(ys), "y1": max(ys),
                          "h": max(ys)-min(ys)})
        if len(items) < 2:
            return []
        med_h = float(np.median([it["h"] for it in items])) or 10.0

        # --- batas kolom: cari celah-X kosong (band tanpa teks) ---
        cover = np.zeros(w, dtype=np.int32)
        for it in items:
            cover[max(0, int(it["x0"])):min(w, int(it["x1"]))] += 1
        thr = max(1, int(cover.max() * 0.15))
        low = cover <= thr
        gaps, i = [], 0
        while i < w:
            if low[i]:
                j = i
                while j < w and low[j]:
                    j += 1
                if i > w * 0.03 and j < w * 0.97:
                    gaps.append((i, j, j - i))
                i = j
            else:
                i += 1
        min_gap = max(med_h * 1.5, w * 0.045)
        big = sorted((g for g in gaps if g[2] >= min_gap), key=lambda g: g[2], reverse=True)[:5]
        splits = sorted(int((g[0] + g[1]) / 2) for g in big)
        n_cols = len(splits) + 1

        def col_of(cx):
            c = 0
            for s in splits:
                if cx > s:
                    c += 1
            return c

        # --- kelompokkan item jadi baris berdasarkan TUMPANG-TINDIH rentang-Y.
        #     Dua sel dianggap sebaris bila rentang Y-nya bersinggungan cukup,
        #     walau pusatnya sedikit bergeser (foto miring). Ini mencegah kolom
        #     kiri & kanan "jatuh" ke baris berbeda (baris setengah kosong). ---
        items_sorted = sorted(items, key=lambda r: r["cy"])
        rows_env = []   # tiap baris: {"y0","y1","items":[...]}
        for it in items_sorted:
            placed = False
            for row in rows_env:
                inter = min(it["y1"], row["y1"]) - max(it["y0"], row["y0"])
                shorter = max(1.0, min(it["y1"]-it["y0"], row["y1"]-row["y0"]))
                row_cy = float(np.mean([x["cy"] for x in row["items"]]))
                # sebaris bila (a) rentang-Y tumpang tindih >= 30% tinggi sel
                # terpendek, DAN (b) pusat-Y cukup dekat (toleran kemiringan,
                # tapi tak menggabung dua baris berbeda).
                if inter >= shorter * 0.45 and abs(it["cy"] - row_cy) <= med_h * 0.5:
                    row["items"].append(it)
                    row["y0"] = min(row["y0"], it["y0"])
                    row["y1"] = max(row["y1"], it["y1"])
                    placed = True
                    break
            if not placed:
                rows_env.append({"y0": it["y0"], "y1": it["y1"], "items": [it]})

        rows_env.sort(key=lambda r: (r["y0"] + r["y1"]) / 2)

        # --- tiap baris: pisahkan per kolom berdasarkan x ---
        out = []
        for row in rows_env:
            colmap = {}
            for it in sorted(row["items"], key=lambda r: r["x0"]):
                c = col_of(it["cx"])
                colmap[c] = (colmap.get(c, "") + " " + it["text"]).strip()
            row_cols = [colmap.get(c, "") for c in range(n_cols)]
            if any(rc.strip() for rc in row_cols):
                out.append(row_cols)
        return out

    def process_blocks(self, blocks: List[dict],
                        spell_corrector=None, table_prep: str = "lengkap") -> List[dict]:
        """Dispatch OCR/handling sesuai class tiap blok.
        spell_corrector: instance SpellCorrectorWrapper (None = tanpa koreksi).
        table_prep: mode pra-pemrosesan tabel ('asli'/'upscale'/'lengkap')."""
        for blk in blocks:
            cname = blk["class_name"]

            # Sumber OCR = crop_corrected (foto bersih hasil koreksi perspektif),
            # BUKAN crop_enhanced. crop_enhanced sudah dipertajam untuk tampilan;
            # meng-OCR dari sana (apalagi tabel yang akhirnya dipertajam 2x)
            # merusak bentuk huruf. crop_corrected = BGR -> ubah ke RGB utk OCR.
            _src = blk.get("crop_corrected")
            ocr_src = (cv2.cvtColor(_src, cv2.COLOR_BGR2RGB)
                       if _src is not None and getattr(_src, "ndim", 0) == 3 else _src)

            if cname in CODE_CLASSES:
                lines = self.extract_text_lines(ocr_src)
                blk["text"] = "\n".join(lines).strip()
                blk["keep"] = bool(blk["text"])
                # Kode tidak dikoreksi ejaan (nama variabel, command, dll)

            elif cname in TEXT_CLASSES:
                lines = self.extract_text_lines(ocr_src)
                if cname == "Heading1":
                    # Pertahankan baris terpisah (mis. "BAB I" / "PENDAHULUAN")
                    # sebagai line-break dalam SATU paragraf, bukan digabung
                    # jadi 1 baris dengan spasi.
                    raw = "\n".join(lines).strip()
                    if spell_corrector:
                        # Koreksi tiap baris terpisah, preserve struktur multi-baris
                        corrected_lines = [spell_corrector.correct_text(l) for l in raw.split("\n")]
                        blk["text"] = "\n".join(corrected_lines)
                    else:
                        blk["text"] = raw
                else:
                    raw = " ".join(lines).strip()
                    blk["text"] = spell_corrector.correct_text(raw) if spell_corrector else raw
                # Hallaman (nomor halaman) kini DISERTAKAN; posisinya diatur
                # saat ekspor (kanan-atas / tengah-bawah, tergantung Heading1).
                blk["keep"] = bool(blk["text"])

            elif cname in IMAGE_CLASSES:
                blk["text"] = ""
                blk["keep"] = True

            elif cname in TABLE_CLASSES:
                # Baca tabel sebagai baris berkolom (kolom kiri lalu kanan), urut
                # atas->bawah. Tidak membangun tabel; hanya teks yang sejajar.
                rows = self.table_to_rows(ocr_src, table_prep)
                if spell_corrector:
                    rows = [[spell_corrector.correct_text(c) for c in r] for r in rows]
                blk["table_rows"] = rows
                tbl_text = "\n".join("\t".join(c for c in r).rstrip()
                                     for r in rows if any(c.strip() for c in r)).strip()
                # PRINSIP: tabel tidak boleh ada baris kosong -> Enter tidak lebih
                # dari satu kali berturut-turut.
                blk["text"] = re.sub(r"\n{2,}", "\n", tbl_text)
                blk["table_grid"] = None
                blk["table_as_text"] = True
                blk["keep"] = bool(blk["text"])
            else:
                blk["text"] = ""
                blk["keep"] = False
        return blocks

    @staticmethod
    def draw_overlays(rgb_image: np.ndarray, blocks: List[dict]) -> np.ndarray:
        vis = rgb_image.copy()
        for b in blocks:
            color = CLASS_COLORS.get(b["class_id"], (120, 120, 120))
            x0, y0, x1, y1 = b["bbox"]
            cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
            snippet = (b.get("text", "") or "")[:16]
            label = f'{b["class_name"]}: {snippet}' if snippet else b["class_name"]
            cv2.putText(vis, label, (x0, max(y0 - 5, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
        return vis


# ══════════════════════════════════════════════════════════════════════════════
#  SPELL CORRECTOR  — koreksi ejaan per-kata (Bahasa Indonesia)
# ══════════════════════════════════════════════════════════════════════════════

# Daftar kata Indonesia yang umum muncul dalam dokumen akademik/TA.
# Digunakan sebagai kamus fallback ketika pyspellchecker 0.9.0 tidak
# menyertakan kamus 'id' built-in (hanya en, es, pt, de, fr, ar, eu, lv, nl, ru).
_ID_WORDS = (
    "yang dan di ke dari pada untuk dengan adalah akan telah ini itu ada tidak "
    "atau juga bisa dapat serta sebagai oleh dalam bahwa lebih sudah semua kita "
    "para antara karena tetapi namun jika saat setelah sebelum hanya lain masih "
    "melalui tersebut sangat setiap berbagai beberapa secara seperti oleh karena "
    "sistem penelitian data model hasil metode proses informasi gambar bahasa "
    "dokumen teknologi pengguna aplikasi analisis pengembangan implementasi "
    "evaluasi pengujian pelatihan jaringan komputer kamera video deteksi "
    "klasifikasi akurasi kualitas nilai tingkat jumlah waktu cara jenis bentuk "
    "fungsi struktur algoritma arsitektur parameter dataset fitur kelas label "
    "piksel citra objek teks pengolahan pemrosesan pengenalan pembelajaran "
    "rekognisi segmentasi pelabelan anotasi validasi optimasi bobot lapisan "
    "neuron aktivasi kerugian kehilangan gradien konvolusi pooling normalisasi "
    "dropout regularisasi batch epoch iterasi presisi recall tepat benar salah "
    "positif negatif matriks vektor tensor skalar dimensi ukuran resolusi mesin "
    "buatan kecerdasan visi penglihatan warna grayscale biner ambang batas "
    "segmen region foto halaman paragraf judul huruf angka kata kalimat font "
    "membaca menulis menyimpan memuat mengolah memproses percobaan pembahasan "
    "kesimpulan saran universitas fakultas mahasiswa dosen pendahuluan latar "
    "belakang masalah tujuan manfaat tinjauan pustaka dasar teori metodologi "
    "memori penyimpanan komunikasi efisiensi kompleksitas kecepatan basis query "
    "tabel kolom baris rekaman entitas atribut antarmuka tombol menu tampilan "
    "layar input output program variabel konstanta array kondisi rekursi "
    "perancangan desain spesifikasi kebutuhan fungsional verifikasi deployment "
    "performa bandwidth skalabilitas reliabilitas keamanan autentikasi enkripsi "
    "metadata konfigurasi pengaturan properti format standar protokol layanan "
    "pengembang klien server middleware versi pembaruan perbaikan fitur rilis "
    "sumber lisensi referensi kutipan kuantitatif kualitatif deskriptif "
    "komparatif populasi sampel responden instrumen kuesioner wawancara "
    "statistik frekuensi persentase rata-rata deviasi korelasi regresi "
    "hipotesis signifikansi makalah jurnal artikel prosiding konferensi seminar "
    "pengukuran perhitungan perbandingan penggunaan pemanfaatan penerapan "
    "pembangunan penyusunan pelaksanaan pencapaian peningkatan pengurangan "
    "penambahan perubahan perbaikan penurunan kenaikan peningkatan pengujian "
    "pemeriksaan penilaian pengamatan percobaan perkiraan prediksi identifikasi "
    "pencarian penyaringan pengurutan pengelompokan pemilahan pemetaan "
    "pencocokan penggabungan pemisahan penghapusan penyisipan pembaruan "
    "penyimpanan pengambilan pemrosesan pengendalian pengawasan pemantauan "
    "berdasarkan digunakan dilakukan diperoleh diterapkan dihasilkan disajikan "
    "disimpan dianalisis dievaluasi dibandingkan diuji dilatih dikembangkan "
    "menggunakan melakukan memperoleh menerapkan menghasilkan menyajikan "
    "menyimpan menganalisis mengevaluasi membandingkan menguji melatih "
    "mengembangkan meningkatkan mengurangi menambah mengubah memperbaiki "
    "menurunkan menaikkan membangun menyusun melaksanakan mencapai "
    "perlu penting utama pertama kedua ketiga keempat selanjutnya kemudian "
    "akhirnya secara keseluruhan pada umumnya khususnya terutama yaitu "
    "seperti misalnya contohnya antara lain diantaranya masing-masing "
    "sesuai berdasarkan menurut terhadap terkait berkaitan berhubungan "
    "berpengaruh berdampak bergantung mempengaruhi berdampak mengakibatkan "
    "menyebabkan menghasilkan menunjukkan membuktikan mendukung menguatkan "
    "peneliti penulis pembaca pengguna operator administrator pengembang "
    "proses prosedur langkah tahap fase metode teknik pendekatan strategi "
    "konsep teori model kerangka paradigma perspektif sudut pandang "
    "kondisi keadaan situasi lingkungan konteks faktor aspek elemen komponen "
    "bagian bagian unit modul subsistem sistem keseluruhan total agregat "
    "penggunaan pemakaian penerapan pemanfaatan implementasi operasional "
    "efektif efisien optimal akurat tepat presisi konsisten stabil andal "
    "cepat lambat rendah tinggi besar kecil panjang pendek lebar sempit "
    "dalam dangkal tebal tipis berat ringan kasar halus keras lunak "
    "terkait berkaitan relevan penting signifikan berarti bermakna berguna "
    "bermanfaat berhasil sukses gagal bermasalah terhambat terganggu "
    "tersedia tidaktersedia aktif nonaktif hidup mati terhubung terputus"
).split()
# Deduplikasi sambil pertahankan urutan
_ID_WORDS_SET = list(dict.fromkeys(w for w in _ID_WORDS if len(w) > 2))


class SpellCorrectorWrapper:
    """Pembungkus pyspellchecker untuk koreksi ejaan hasil OCR per-kata.

    Strategi inisialisasi (berurutan):
      1. Coba SpellChecker(language='id')  → berhasil jika versi mendukung
      2. Fallback: SpellChecker(language=None) + kamus Indonesia embedded
         (menangani pyspellchecker 0.9.0 yang tidak menyertakan kamus 'id')
      3. Jika pyspellchecker belum terinstall sama sekali → nonaktif, teks
         dikembalikan apa adanya (tidak crash)

    Aturan SKIP — token berikut TIDAK dikoreksi:
      - Kata ≤ min_word_len karakter (kata hubung, preposisi pendek)
      - Semua huruf BESAR → akronim/singkatan (OCR, SIBI, BAB, CNN)
      - Diawali angka  → sitasi [1], nilai 97.5
    """

    def __init__(self, language: str = "id", min_word_len: int = 3):
        self.min_word_len = min_word_len
        self.checker = None
        self.ready = False
        self._source = "—"

        if not (_SPELLCHECKER_AVAILABLE and _SpellChecker is not None):
            return

        # Coba 1: bahasa built-in (berhasil di pyspellchecker < 0.9.0 atau
        #         jika versi mendukung 'id')
        try:
            self.checker = _SpellChecker(language=language)
            self.ready = True
            self._source = f"pyspellchecker (built-in '{language}')"
            return
        except Exception:
            pass

        # Coba 2: kamus Indonesia embedded (fallback pyspellchecker 0.9.0)
        try:
            self.checker = _SpellChecker(language=None, case_sensitive=False)
            self.checker.word_frequency.load_words(_ID_WORDS_SET)
            self.ready = True
            self._source = f"kamus Indonesia embedded ({len(_ID_WORDS_SET)} kata)"
        except Exception as e:
            # Coba 3: satu-satunya yang tersedia mungkin bahasa Inggris
            try:
                self.checker = _SpellChecker(language="en")
                self.ready = True
                self._source = "pyspellchecker (en, fallback terakhir)"
            except Exception:
                pass  # benar-benar tidak bisa dimuat

    @property
    def status_label(self) -> str:
        if not self.ready:
            return "⚠️ SpellChecker tidak aktif"
        return f"✅ SpellChecker aktif — {self._source}"

    def correct_text(self, text: str) -> str:
        """Koreksi ejaan satu blok teks. Kembalikan teks asli jika checker
        tidak tersedia atau tidak ada koreksi yang diperlukan."""
        if not self.ready or not text:
            return text
        return " ".join(self._correct_token(t) for t in text.split())

    def _correct_token(self, token: str) -> str:
        """Koreksi satu token, pertahankan tanda baca dan kapitalisasi."""
        m = re.match(r'^([^a-zA-Z]*)([a-zA-Z].*[a-zA-Z]|[a-zA-Z]?)([^a-zA-Z]*)$', token)
        if not m:
            return token
        prefix, core, suffix = m.group(1), m.group(2), m.group(3)

        if (not core or len(core) <= self.min_word_len or
                core.isupper() or core[0].isdigit() or "-" in core):
            return token

        try:
            correction = self.checker.correction(core.lower())
        except Exception:
            return token

        if not correction or correction == core.lower():
            return token

        if core[0].isupper():
            correction = correction[0].upper() + correction[1:]

        return prefix + correction + suffix



# ══════════════════════════════════════════════════════════════════════════════
#  DOCUMENT EXPORTER  (.docx)
# ══════════════════════════════════════════════════════════════════════════════
class DocumentExporter:
    """Membangun dokumen Word dari blok-blok hasil segmentasi + konfigurasi."""

    ALIGN = {
        "Kiri": WD_ALIGN_PARAGRAPH.LEFT, "Kanan": WD_ALIGN_PARAGRAPH.RIGHT,
        "Tengah": WD_ALIGN_PARAGRAPH.CENTER, "Justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
    }
    PAGE_SIZES = {
        "A4": (21.0, 29.7), "Letter": (21.59, 27.94),
        "Legal": (21.59, 35.56), "A3": (29.7, 42.0), "A5": (14.8, 21.0),
    }

    def build(self, blocks: List[dict], cfg: dict, source_width_px: Optional[int] = None) -> DocxDocument:
        doc = DocxDocument()
        self._apply_page(doc, cfg)
        self._set_normal_style(doc, cfg)
        content_w_cm = self._content_width_cm(cfg)

        # Aturan nomor halaman: jika ADA Heading1 -> tengah bawah (footer);
        # jika TIDAK ada Heading1 -> kanan atas (header).
        kept = [b for b in blocks if b.get("keep", True)]
        has_h1 = any(b["class_name"] == "Heading1" and (b.get("text") or "").strip()
                     for b in kept)
        page_nums = [(b.get("text") or "").strip() for b in kept
                     if b["class_name"] == "Hallaman" and (b.get("text") or "").strip()]
        page_num_text = page_nums[0] if page_nums else ""

        for blk in blocks:
            if not blk.get("keep", True):
                continue
            cname = blk["class_name"]
            text = (blk.get("text") or "").strip()

            if cname == "Heading1" and text:
                self._h1(doc, text, cfg)
            elif cname == "Heading2" and text:
                self._h2(doc, text, cfg)
            elif cname == "Paragraf" and text:
                self._para(doc, text, cfg, indent=True)
            elif cname == "Point" and text:
                self._para(doc, text, cfg, indent=False)
            elif cname == "Caption" and text:
                self._caption(doc, text, cfg)
            elif cname == "Kode" and text:
                self._kode(doc, text, cfg)
            elif cname == "Hallaman":
                continue   # ditangani lewat header/footer di bawah
            elif cname in IMAGE_CLASSES:
                self._image(doc, blk, content_w_cm, source_width_px)
            elif cname in TABLE_CLASSES:
                # tabel sebagai teks berkolom: tiap baris -> satu paragraf dengan
                # tab stop, sehingga kolom kiri & kanan tampak sejajar.
                rows = blk.get("table_rows")
                if not rows and text:
                    rows = [ln.split("\t") for ln in text.split("\n") if ln.strip()]
                if rows:
                    self._table_grid(doc, rows, cfg, content_w_cm)
                else:
                    self._image(doc, blk, content_w_cm, source_width_px)

        if page_num_text:
            self._page_number(doc, page_num_text, cfg, center=has_h1)
        return doc

    def to_bytes(self, doc: DocxDocument) -> bytes:
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()

    # ── helpers ──────────────────────────────────────────────────────────────
    def _apply_page(self, doc, cfg):
        sec = doc.sections[0]
        w_cm, h_cm = self.PAGE_SIZES.get(cfg.get("page_size","A4"), (21.0,29.7))
        if cfg.get("page_orient","Portrait") == "Landscape":
            w_cm, h_cm = h_cm, w_cm
        sec.page_width  = Cm(w_cm)
        sec.page_height = Cm(h_cm)
        sec.top_margin    = Cm(float(cfg.get("margin_top",    2.5)))
        sec.bottom_margin = Cm(float(cfg.get("margin_bottom", 2.5)))
        sec.left_margin   = Cm(float(cfg.get("margin_left",   2.5)))
        sec.right_margin  = Cm(float(cfg.get("margin_right",  2.5)))

    def _content_width_cm(self, cfg) -> float:
        w_cm, h_cm = self.PAGE_SIZES.get(cfg.get("page_size","A4"), (21.0,29.7))
        if cfg.get("page_orient","Portrait") == "Landscape":
            w_cm, h_cm = h_cm, w_cm
        return w_cm - float(cfg.get("margin_left",2.5)) - float(cfg.get("margin_right",2.5))

    def _set_normal_style(self, doc, cfg):
        style = doc.styles["Normal"]
        style.font.name = cfg.get("font_family","Times New Roman")
        style.font.size = Pt(int(cfg.get("font_size", 12)))

    def _h1(self, doc, text, cfg):
        h1c = cfg.get("heading1", {})
        p = doc.add_paragraph()
        # text bisa multi-baris (mis. "BAB I\nPENDAHULUAN") -> dirender
        # sebagai 1 paragraf dengan line-break (Shift+Enter), bukan
        # paragraf terpisah, supaya tetap satu kesatuan Heading1.
        lines = text.split("\n")
        for i, line in enumerate(lines):
            r = p.add_run(line)
            r.font.name = h1c.get("font", "Times New Roman")
            r.font.size = Pt(int(h1c.get("size", 14)))
            r.font.bold = bool(h1c.get("bold", True))
            if i < len(lines) - 1:
                r.add_break()
        p.alignment = self.ALIGN.get(h1c.get("align","Tengah"), WD_ALIGN_PARAGRAPH.CENTER)
        p.paragraph_format.space_after  = Pt(6)
        p.paragraph_format.space_before = Pt(12)

    def _h2(self, doc, text, cfg):
        h2c = cfg.get("heading2", {})
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.font.name = h2c.get("font","Times New Roman")
        r.font.size = Pt(int(h2c.get("size", 12)))
        r.font.bold = bool(h2c.get("bold", True))
        p.alignment = self.ALIGN.get(h2c.get("align","Kiri"), WD_ALIGN_PARAGRAPH.LEFT)
        p.paragraph_format.space_after  = Pt(4)
        p.paragraph_format.space_before = Pt(8)

    def _table_grid(self, doc, rows, cfg, content_w_cm):
        """Render blok tabel sebagai TABEL WORD ASLI bergaris penuh, dengan
        baris pertama sebagai header (tebal). Baris yang hanya berisi satu sel
        (lanjutan teks sel yang terpotong) digabung ke baris sebelumnya."""
        n_cols = max((len(r) for r in rows), default=1)
        norm = [list(r) + [""] * (n_cols - len(r)) for r in rows]
        merged = []
        for r in norm:
            cells = [c.strip() for c in r]
            ne = [i for i, c in enumerate(cells) if c]
            if len(ne) == 1 and merged:
                # lanjutan sel (mis. nama dataset yang turun baris) -> gabung
                ci = ne[0]
                merged[-1][ci] = (merged[-1][ci] + " " + cells[ci]).strip()
            elif any(cells):
                merged.append(cells)
        if not merged:
            return
        fname = cfg.get("font_family", "Times New Roman")
        fsize = int(cfg.get("font_size", 12))
        table = doc.add_table(rows=len(merged), cols=n_cols)
        table.style = "Table Grid"          # garis penuh semua sel
        table.autofit = True
        for ri, row in enumerate(merged):
            for ci in range(n_cols):
                cell = table.cell(ri, ci)
                cell.text = ""
                para = cell.paragraphs[0]
                run = para.add_run(row[ci] if ci < len(row) else "")
                run.font.name = fname
                run.font.size = Pt(fsize)
                if ri == 0:
                    run.font.bold = True     # baris pertama = header
        doc.add_paragraph().paragraph_format.space_after = Pt(4)

    def _para(self, doc, text, cfg, indent: bool = True):
        p = doc.add_paragraph()
        if indent:
            p.paragraph_format.first_line_indent = Cm(1.25)
        p.alignment = self.ALIGN.get(cfg.get("paragraph_align","Justify"), WD_ALIGN_PARAGRAPH.JUSTIFY)
        r = p.add_run(text)
        r.font.name = cfg.get("font_family","Times New Roman")
        r.font.size = Pt(int(cfg.get("font_size", 12)))
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = Pt(int(cfg.get("font_size",12)) * 1.5)

    def _caption(self, doc, text, cfg):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        r.font.name = cfg.get("font_family","Times New Roman")
        r.font.size = Pt(max(int(cfg.get("font_size",12)) - 1, 8))
        r.font.italic = True
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after  = Pt(10)

    def _kode(self, doc, text, cfg):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(0.5)
        lines = text.split("\n")
        for i, line in enumerate(lines):
            r = p.add_run(line)
            r.font.name = "Courier New"
            r.font.size = Pt(max(int(cfg.get("font_size",12)) - 1, 8))
            if i < len(lines) - 1:
                r.add_break()
        self._shade_paragraph(p, "F2F2F2")   # latar abu gaya kode
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after  = Pt(8)

    @staticmethod
    def _shade_paragraph(p, fill_hex: str = "F2F2F2"):
        """Beri warna latar (shading) pada satu paragraf."""
        pPr = p._p.get_or_add_pPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), fill_hex)
        pPr.append(shd)

    def _page_number(self, doc, text, cfg, center: bool):
        """Tulis nomor halaman: center=True -> tengah bawah (footer);
        center=False -> kanan atas (header)."""
        sec = doc.sections[0]
        region = sec.footer if center else sec.header
        region.is_linked_to_previous = False
        p = region.paragraphs[0] if region.paragraphs else region.add_paragraph()
        for r in list(p.runs):
            r.text = ""
        run = p.add_run(text)
        run.font.name = cfg.get("font_family", "Times New Roman")
        run.font.size = Pt(max(int(cfg.get("font_size", 12)) - 2, 8))
        p.alignment = (WD_ALIGN_PARAGRAPH.CENTER if center
                       else WD_ALIGN_PARAGRAPH.RIGHT)

    def _image(self, doc, blk, content_w_cm, source_width_px):
        crop = blk.get("crop_corrected")
        if crop is None or crop.size == 0:
            return
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        png_bytes = self._np_to_png_bytes(rgb)
        if png_bytes is None:
            return

        bw = blk["bbox"][2] - blk["bbox"][0]
        ratio = (bw / source_width_px) if source_width_px else 0.8
        target_w = max(min(content_w_cm * ratio, content_w_cm), 3.0)

        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(io.BytesIO(png_bytes), width=Cm(target_w))
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after  = Pt(2)

    def _table(self, doc, blk, cfg) -> bool:
        cells = blk.get("table_cells")
        n_rows, n_cols = blk.get("table_dims", (0, 0))
        if not cells or n_rows < 1 or n_cols < 1:
            return False
        table = doc.add_table(rows=n_rows, cols=n_cols)
        try:
            table.style = "Table Grid"
        except Exception:
            pass
        for r in range(n_rows):
            for c in range(n_cols):
                cell = table.cell(r, c)
                cell.text = cells[r][c]
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in p.runs:
                        run.font.size = Pt(max(int(cfg.get("font_size",12)) - 2, 8))
                        run.font.name = cfg.get("font_family","Times New Roman")
        doc.add_paragraph()
        return True

    @staticmethod
    def _np_to_png_bytes(rgb_array: np.ndarray) -> Optional[bytes]:
        try:
            img = Image.fromarray(rgb_array)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        except Exception:
            return None


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE & TEMPLATE KONFIGURASI
# ══════════════════════════════════════════════════════════════════════════════
TEMPLATES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates.json")
DEFAULT_TEMPLATE_NAME = "Default"


def _default_cfg_values() -> dict:
    """Nilai konfigurasi bawaan (template 'Default')."""
    return {
        "font_family": "Times New Roman",
        "font_size": 12,
        "margin_top": 3.0, "margin_bottom": 3.0,
        "margin_left": 4.0, "margin_right": 3.0,
        "paragraph_align": "Justify",
        "page_size": "A4",
        "page_orient": "Portrait",
        "heading1": {"font": "Times New Roman", "size": 14, "bold": True, "align": "Tengah"},
        "heading2": {"font": "Times New Roman", "size": 12, "bold": True, "align": "Kiri"},
    }


DEFAULT_CFG = _default_cfg_values()


def _deepcopy_cfg(cfg: dict) -> dict:
    return json.loads(json.dumps(cfg))


def load_templates() -> dict:
    """Baca semua template dari templates.json (di folder yang sama dengan
    app.py). File & template 'Default' otomatis dibuat jika belum ada —
    template tersimpan PERMANEN di disk sampai dihapus manual."""
    if not os.path.exists(TEMPLATES_FILE):
        templates = {DEFAULT_TEMPLATE_NAME: _default_cfg_values()}
        save_templates(templates)
        return templates
    try:
        with open(TEMPLATES_FILE, "r", encoding="utf-8") as f:
            templates = json.load(f)
        if DEFAULT_TEMPLATE_NAME not in templates:
            templates[DEFAULT_TEMPLATE_NAME] = _default_cfg_values()
            save_templates(templates)
        return templates
    except Exception:
        templates = {DEFAULT_TEMPLATE_NAME: _default_cfg_values()}
        save_templates(templates)
        return templates


def save_templates(templates: dict) -> bool:
    try:
        with open(TEMPLATES_FILE, "w", encoding="utf-8") as f:
            json.dump(templates, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        st.error(f"❌ Gagal menyimpan template: {e}")
        return False


def _apply_template_to_widget_state(template_cfg: dict):
    """Terapkan sebuah template ke cfg AKTIF + ke semua key widget sidebar,
    supaya widget langsung menampilkan nilai baru saat di-rerun (Streamlit
    butuh widget state di-set eksplisit, tidak cukup hanya ubah cfg)."""
    c = _deepcopy_cfg(template_cfg)
    st.session_state["cfg"] = c
    st.session_state["cfg_font_family"] = c.get("font_family", "Times New Roman")
    st.session_state["cfg_font_size"] = int(c.get("font_size", 12))
    st.session_state["m_top"] = float(c.get("margin_top", 3.0))
    st.session_state["m_bot"] = float(c.get("margin_bottom", 3.0))
    st.session_state["m_left"] = float(c.get("margin_left", 4.0))
    st.session_state["m_right"] = float(c.get("margin_right", 3.0))
    h1 = c.get("heading1", {})
    st.session_state["h1_font"] = h1.get("font", "Times New Roman")
    st.session_state["h1_size"] = int(h1.get("size", 14))
    st.session_state["h1_bold"] = bool(h1.get("bold", True))
    st.session_state["h1_align"] = h1.get("align", "Tengah")
    h2 = c.get("heading2", {})
    st.session_state["h2_font"] = h2.get("font", "Times New Roman")
    st.session_state["h2_size"] = int(h2.get("size", 12))
    st.session_state["h2_bold"] = bool(h2.get("bold", True))
    st.session_state["h2_align"] = h2.get("align", "Kiri")
    st.session_state["para_align"] = c.get("paragraph_align", "Justify")
    st.session_state["page_size"] = c.get("page_size", "A4")
    st.session_state["page_orient"] = c.get("page_orient", "Portrait")


def _seed_widget_state_if_absent(cfg: dict):
    """Isi key widget sidebar dari cfg HANYA jika belum ada di session_state.
    Diperlukan karena widget sidebar dikelola lewat `key` saja (tanpa argumen
    value=/index=) untuk menghindari error Streamlit 'widget created with a
    default value but also had its value set via Session State'."""
    h1 = cfg.get("heading1", {})
    h2 = cfg.get("heading2", {})
    mapping = {
        "cfg_font_family": cfg.get("font_family", "Times New Roman"),
        "cfg_font_size": int(cfg.get("font_size", 12)),
        "m_top": float(cfg.get("margin_top", 3.0)),
        "m_bot": float(cfg.get("margin_bottom", 3.0)),
        "m_left": float(cfg.get("margin_left", 4.0)),
        "m_right": float(cfg.get("margin_right", 3.0)),
        "h1_font": h1.get("font", "Times New Roman"),
        "h1_size": int(h1.get("size", 14)),
        "h1_bold": bool(h1.get("bold", True)),
        "h1_align": h1.get("align", "Tengah"),
        "h2_font": h2.get("font", "Times New Roman"),
        "h2_size": int(h2.get("size", 12)),
        "h2_bold": bool(h2.get("bold", True)),
        "h2_align": h2.get("align", "Kiri"),
        "para_align": cfg.get("paragraph_align", "Justify"),
        "page_size": cfg.get("page_size", "A4"),
        "page_orient": cfg.get("page_orient", "Portrait"),
    }
    for k, v in mapping.items():
        if k not in st.session_state:
            st.session_state[k] = v


def init_state():
    defaults = dict(
        cfg=_deepcopy_cfg(DEFAULT_CFG),
        input_mode=None,
        raw_image=None,
        proc_result=None,
        blocks=None,
        trigger_save=False,
        active_template=DEFAULT_TEMPLATE_NAME,
        spell_correction_enabled=False,  # default MATI: kamus kecil sering
                                         # merusak kata yang sudah benar
                                         # (mis. "hingga" -> "tinggi").
        proc_counter=0,                  # token untuk key widget editor per dokumen
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    _seed_widget_state_if_absent(st.session_state["cfg"])


# ══════════════════════════════════════════════════════════════════════════════
#  CACHED RESOURCES
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="⏳ Memuat U-Net model (11 class)...")
def get_doc_processor():
    return DocumentProcessor()

@st.cache_resource(show_spinner="⏳ Memuat EasyOCR (download sekali)...")
def get_ocr_processor():
    return OCRProcessor(["id", "en"])

@st.cache_resource(show_spinner="⏳ Memuat SpellChecker Bahasa Indonesia...")
def get_spell_corrector():
    return SpellCorrectorWrapper(language="id")


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR — CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
FONT_LIST = ["Times New Roman", "Arial", "Calibri", "Georgia",
             "Verdana", "Garamond", "Helvetica", "Courier New"]

def render_sidebar(dp: DocumentProcessor):
    with st.sidebar:
        st.markdown("## ⚙️ Konfigurasi")
        st.divider()
        cfg = st.session_state["cfg"]

        # ── Template Konfigurasi ─────────────────────────────────────────────
        with st.expander("📋 Template Konfigurasi", expanded=True):
            templates = load_templates()
            names = list(templates.keys())
            active = st.session_state.get("active_template", DEFAULT_TEMPLATE_NAME)
            if active not in names:
                active = DEFAULT_TEMPLATE_NAME

            selected = st.selectbox("Pilih Template", names,
                index=names.index(active) if active in names else 0,
                key="template_selector")

            tc1, tc2 = st.columns(2)
            with tc1:
                if st.button("📂 Muat", use_container_width=True,
                             help="Terapkan template terpilih ke konfigurasi saat ini"):
                    _apply_template_to_widget_state(templates[selected])
                    st.session_state["active_template"] = selected
                    st.success(f"Template '{selected}' dimuat!")
                    st.rerun()
            with tc2:
                can_delete = selected != DEFAULT_TEMPLATE_NAME
                if st.button("🗑️ Hapus", use_container_width=True, disabled=not can_delete,
                             help="Template 'Default' tidak bisa dihapus"):
                    templates.pop(selected, None)
                    save_templates(templates)
                    st.session_state["active_template"] = DEFAULT_TEMPLATE_NAME
                    st.success(f"Template '{selected}' dihapus.")
                    st.rerun()

            st.caption("💾 Simpan konfigurasi saat ini sebagai template:")
            new_name = st.text_input("Nama Template", key="new_template_name",
                                     placeholder="mis. Format Skripsi UNIKOM",
                                     label_visibility="collapsed")
            if st.button("💾 Simpan Template", use_container_width=True, type="primary"):
                name = (new_name or "").strip()
                if not name:
                    st.warning("⚠️ Nama template tidak boleh kosong.")
                elif name == DEFAULT_TEMPLATE_NAME:
                    st.warning(f"⚠️ Nama '{DEFAULT_TEMPLATE_NAME}' adalah bawaan sistem, gunakan nama lain.")
                else:
                    is_update = name in templates
                    templates[name] = _deepcopy_cfg(st.session_state["cfg"])
                    save_templates(templates)
                    st.session_state["active_template"] = name
                    st.success(f"✅ Template '{name}' berhasil "
                              f"{'diperbarui' if is_update else 'disimpan'}! (permanen di disk)")
                    st.rerun()

            st.caption("Template tersimpan permanen di `templates.json` — "
                      "tetap ada walau aplikasi ditutup, sampai dihapus manual.")

        with st.expander("🔤 Font & Ukuran Teks", expanded=True):
            cfg["font_family"] = st.selectbox("Jenis Font", FONT_LIST, key="cfg_font_family")
            cfg["font_size"] = st.number_input("Ukuran Font (pt)", 8, 72,
                step=1, key="cfg_font_size")

        with st.expander("📐 Margin Halaman (cm)", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                cfg["margin_top"]  = st.number_input("Atas", 0.5, 10.0,
                    step=0.1, format="%.1f", key="m_top")
                cfg["margin_left"] = st.number_input("Kiri", 0.5, 10.0,
                    step=0.1, format="%.1f", key="m_left")
            with c2:
                cfg["margin_bottom"] = st.number_input("Bawah", 0.5, 10.0,
                    step=0.1, format="%.1f", key="m_bot")
                cfg["margin_right"]  = st.number_input("Kanan", 0.5, 10.0,
                    step=0.1, format="%.1f", key="m_right")

        with st.expander("📌 Heading 1", expanded=False):
            h1 = cfg["heading1"]
            h1["font"] = st.selectbox("Font H1", FONT_LIST, key="h1_font")
            h1["size"] = st.number_input("Ukuran H1 (pt)", 8, 72, step=1, key="h1_size")
            h1["bold"] = st.checkbox("Bold", key="h1_bold")
            h1["align"] = st.selectbox("Align", ["Kiri","Kanan","Tengah","Justify"], key="h1_align")

        with st.expander("📍 Heading 2", expanded=False):
            h2 = cfg["heading2"]
            h2["font"] = st.selectbox("Font H2", FONT_LIST, key="h2_font")
            h2["size"] = st.number_input("Ukuran H2 (pt)", 8, 72, step=1, key="h2_size")
            h2["bold"] = st.checkbox("Bold", key="h2_bold")
            h2["align"] = st.selectbox("Align", ["Kiri","Kanan","Tengah","Justify"], key="h2_align")

        with st.expander("¶ Paragraf", expanded=False):
            cfg["paragraph_align"] = st.selectbox("Alignment Paragraf",
                ["Kiri","Kanan","Tengah","Justify"], key="para_align")
            st.caption("↵ Tab 1× otomatis di awal setiap paragraf (1,25 cm). "
                       "Point tidak diberi indent (mengikuti penomoran asli).")

        with st.expander("📄 Halaman", expanded=False):
            cfg["page_size"] = st.selectbox("Ukuran Kertas", ["A4","Letter","Legal","A3","A5"], key="page_size")
            cfg["page_orient"] = st.selectbox("Orientasi", ["Portrait","Landscape"], key="page_orient")

        with st.expander("ℹ️ Style Otomatis (tetap)", expanded=False):
            st.caption("""
            - **Kode** → font Courier New, latar abu (gaya kode)
            - **Caption** → italic, center, sedikit lebih kecil
            - **Gambar/Rumus** → disisipkan sebagai gambar, center
            - **Tabel** → tabel Word asli bergaris penuh, baris pertama header (tebal); isi sel via OCR
            - **Hallaman** → kanan-atas bila tak ada Heading1, tengah-bawah bila ada Heading1
            - **Ukuran/Orientasi kertas** → diterapkan pada file Word; preview ikut menyesuaikan lebar
            """)

        with st.expander("🔤 OCR & Auto Koreksi Ejaan", expanded=True):
            enabled = st.toggle(
                "Auto Koreksi Ejaan",
                value=st.session_state.get("spell_correction_enabled", False),
                key="spell_correction_toggle",
                help="Koreksi kata yang salah eja hasil OCR secara otomatis (Bahasa Indonesia). "
                     "Default MATI: kamus bawaan masih kecil sehingga kadang mengubah "
                     "kata yang sudah benar. Aktifkan hanya bila kamus sudah lengkap.",
            )
            st.session_state["spell_correction_enabled"] = enabled

            if enabled:
                if _SPELLCHECKER_AVAILABLE:
                    # sc mungkin belum ada di sini (sebelum main() dipanggil),
                    # pakai indikator sederhana berdasarkan ketersediaan library
                    sc_obj = get_spell_corrector()
                    if sc_obj.ready:
                        st.markdown(
                            f'<span class="badge-ok">{sc_obj.status_label}</span>',
                            unsafe_allow_html=True)
                    else:
                        st.markdown(
                            '<span class="badge-warn">⚠️ SpellChecker gagal dimuat</span>',
                            unsafe_allow_html=True)
                else:
                    st.markdown('<span class="badge-warn">⚠️ SpellChecker: belum terinstall</span>',
                                unsafe_allow_html=True)
                    st.caption("Jalankan: `pip install pyspellchecker` di venv untuk mengaktifkan.")
            else:
                st.caption("Auto koreksi dimatikan — teks OCR tidak diubah.")

            st.caption("""
            **Aturan koreksi:**
            - Kata ≤ 3 huruf → tidak dikoreksi (kata hubung, preposisi)
            - Kata SEMUA HURUF BESAR → skip (akronim: OCR, SIBI, BAB)
            - Angka & tanda baca → dipertahankan apa adanya
            - Huruf kapital awal → dipertahankan setelah koreksi
            """)

            st.markdown("---")
            prep_label = {"Lengkap (upscale + kontras + tajam)": "lengkap",
                          "Upscale saja": "upscale",
                          "Asli (tanpa pra-pemrosesan)": "asli"}
            choice = st.radio(
                "Pra-pemrosesan citra TABEL (uji untuk OCR)",
                list(prep_label.keys()),
                index=0,
                help="Bandingkan kualitas OCR tabel: 'Asli' = crop apa adanya, "
                     "'Upscale saja' = hanya perbesar, 'Lengkap' = perbesar + "
                     "kontras (CLAHE) + penajaman (unsharp). Proses ulang foto "
                     "yang sama dengan tiap mode untuk melihat mana yang typo-nya paling sedikit.")
            st.session_state["table_prep"] = prep_label[choice]
            st.caption("Catatan: ubah mode lalu **proses ulang** gambar untuk membandingkan.")

        st.divider()
        st.markdown("**Status Sistem**")
        if dp.model_ready:
            st.markdown('<span class="badge-ok">✅ U-Net: 11-class weights loaded</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="badge-warn">⚠️ U-Net: weights belum ada (fallback)</span>', unsafe_allow_html=True)
            st.caption("Letakkan `document_unet.pth` di folder `weights/`.")
            if getattr(dp, "load_error", None):
                st.caption(f"Detail: {dp.load_error}")

        if torch.cuda.is_available():
            st.markdown(f'<span class="badge-gpu">🚀 GPU: {torch.cuda.get_device_name(0)}</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="badge-warn">💻 CPU mode</span>', unsafe_allow_html=True)

        st.session_state["cfg"] = cfg


def _idx(lst: list, val) -> int:
    return lst.index(val) if val in lst else 0


def _crop_to_data_uri(crop_bgr: np.ndarray) -> str:
    import base64
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════
def main():
    init_state()
    dp  = get_doc_processor()
    ocr = get_ocr_processor()
    sc  = get_spell_corrector()   # SpellCorrectorWrapper (cached)
    exp = DocumentExporter()

    render_sidebar(dp)

    st.markdown('<p class="app-title">📄 Document Scanner</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="app-subtitle">Pemindai Dokumen Fisik → Digital &nbsp;|&nbsp; '
        'U-Net Semantic Segmentation (11 class) + EasyOCR</p>', unsafe_allow_html=True)
    st.divider()

    col_a, col_b, col_c, col_d = st.columns([1, 1, 1, 1])
    with col_a:
        if st.button("📷 Foto", use_container_width=True, type="primary"):
            st.session_state["input_mode"] = "camera"
            st.session_state["raw_image"] = None
    with col_b:
        if st.button("📁 Browse", use_container_width=True):
            st.session_state["input_mode"] = "upload"
            st.session_state["raw_image"] = None
    with col_c:
        save_disabled = st.session_state["blocks"] is None
        if st.button("💾 Simpan (.docx)", use_container_width=True, disabled=save_disabled):
            st.session_state["trigger_save"] = True
    with col_d:
        if st.button("🔄 Reset", use_container_width=True):
            for k in ["raw_image","proc_result","blocks","input_mode","trigger_save"]:
                st.session_state[k] = None if k != "trigger_save" else False
            st.rerun()

    st.divider()

    mode = st.session_state["input_mode"]
    if mode == "camera":
        st.markdown("#### 📷 Kamera — Arahkan ke Dokumen")
        cam = st.camera_input("Ambil foto dokumen")
        if cam:
            img = ImageOps.exif_transpose(Image.open(cam).convert("RGB"))
            arr = np.array(img)
            st.session_state["raw_image"] = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif mode == "upload":
        st.markdown("#### 📁 Browse — Pilih File Gambar")
        uf = st.file_uploader("Upload file gambar dokumen",
            type=["jpg","jpeg","png","bmp","tiff","webp"])
        if uf:
            # exif_transpose: foto dari HP (terutama Android/Samsung) sering
            # menyimpan data piksel mentah + tag EXIF Orientation terpisah.
            # Tanpa ini, gambar bisa tampil miring 90/180/270° meski di
            # galeri/viewer normal terlihat tegak lurus.
            img = ImageOps.exif_transpose(Image.open(uf).convert("RGB"))
            arr = np.array(img)
            st.session_state["raw_image"] = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    raw = st.session_state["raw_image"]

    if raw is not None:
        col_proc, col_info = st.columns([2, 3])
        with col_proc:
            if st.button("🔬 Proses Dokumen", use_container_width=True, type="primary"):
                with st.spinner("🧠 U-Net: Segmentasi semantik (11 class)..."):
                    result = dp.run(raw, ocr_reader=ocr.reader)
                    st.session_state["proc_result"] = result

                with st.spinner("📦 Mengekstrak blok dokumen..."):
                    blocks = dp.extract_blocks(result["seg_mask"], result["corrected"], result["enhanced"])

                spell_enabled = st.session_state.get("spell_correction_enabled", True)
                active_corrector = sc if (spell_enabled and sc.ready) else None
                ocr_label = "🔍 EasyOCR + Auto Koreksi" if active_corrector else "🔍 EasyOCR"
                with st.spinner(f"{ocr_label}: memproses {len(blocks)} blok..."):
                    blocks = ocr.process_blocks(blocks, spell_corrector=active_corrector,
                                                table_prep=st.session_state.get("table_prep", "lengkap"))
                    st.session_state["blocks"] = blocks
                    # Ganti token dokumen -> key widget editor jadi unik per
                    # dokumen, mencegah nilai widget dokumen lama "nyangkut".
                    st.session_state["proc_counter"] = st.session_state.get("proc_counter", 0) + 1

                st.success(f"✅ Selesai! {len(blocks)} blok terdeteksi."
                          f"{' 🔤 Koreksi aktif' if active_corrector else ''}")

        with col_info:
            blocks = st.session_state.get("blocks")
            if blocks:
                counts: Dict[str, int] = {}
                for b in blocks:
                    counts[b["class_name"]] = counts.get(b["class_name"], 0) + 1
                summary = " &nbsp;|&nbsp; ".join(f"{k}: **{v}**" for k, v in counts.items())
                st.info(f"📊 {summary}")

        tab_img, tab_blk, tab_prev = st.tabs(
            ["🖼️  Gambar & Segmentasi", "✏️  Blok Terdeteksi", "👁️  Preview Dokumen"])

        # ── Tab: Gambar & Segmentasi ────────────────────────────────────────
        with tab_img:
            pr = st.session_state.get("proc_result")
            if pr is None:
                st.image(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), caption="Gambar asli", use_container_width=True)
                st.info("Klik **Proses Dokumen** untuk melihat hasil segmentasi.")
            else:
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.image(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), caption="📷 Gambar Asli", use_container_width=True)
                with c2:
                    st.image(pr["seg_vis"], caption="🧠 Segmentasi U-Net", use_container_width=True)
                    legend_html = '<div class="legend">'
                    for cid, name in enumerate(CLASS_NAMES):
                        if cid == 0: continue
                        r,g,b = CLASS_COLORS[cid]
                        legend_html += f'<span class="dot" style="background:rgb({r},{g},{b})"></span>{name}&nbsp;&nbsp;'
                    legend_html += '</div>'
                    st.markdown(legend_html, unsafe_allow_html=True)
                with c3:
                    blocks = st.session_state.get("blocks", [])
                    if blocks:
                        overlay = OCRProcessor.draw_overlays(pr["enhanced"], blocks)
                        st.image(overlay, caption="🔍 Blok Terdeteksi", use_container_width=True)
                    else:
                        st.image(pr["enhanced"], caption="✨ Gambar Enhanced", use_container_width=True)

        # ── Tab: Blok Terdeteksi (editor) ────────────────────────────────────
        with tab_blk:
            blocks = st.session_state.get("blocks")
            if blocks is None:
                st.info("Proses dokumen terlebih dahulu.")
            else:
                st.markdown("**Periksa, edit, atau ubah tipe tiap blok sebelum menyimpan:**")
                edited = []
                tok = st.session_state.get("proc_counter", 0)
                for i, blk in enumerate(blocks):
                    cname = blk["class_name"]
                    bid = blk.get("id", i)
                    with st.container():
                        st.markdown('<div class="block-card">', unsafe_allow_html=True)
                        c1, c2, c3 = st.columns([4, 2, 1])

                        with c2:
                            new_type = st.selectbox(f"tipe_{bid}", TYPE_OPTIONS,
                                index=_idx(TYPE_OPTIONS, cname),
                                label_visibility="collapsed", key=f"type_{tok}_{bid}")
                        with c3:
                            keep = st.checkbox("Simpan", value=blk.get("keep", True), key=f"keep_{tok}_{bid}")

                        with c1:
                            if cname in IMAGE_CLASSES:
                                st.image(cv2.cvtColor(blk["crop_corrected"], cv2.COLOR_BGR2RGB),
                                         caption=f"{cname} (blok #{i+1})", width=240)
                                new_text = blk.get("text", "")
                            elif cname in TABLE_CLASSES:
                                st.info(f"📄 Tabel #{i+1} — dibaca sebagai teks per baris "
                                        f"(urut). Silakan rapikan bila perlu:")
                                st.image(cv2.cvtColor(blk["crop_corrected"], cv2.COLOR_BGR2RGB), width=240)
                                new_text = st.text_area(f"txt_{bid}", value=blk.get("text",""),
                                    height=120, label_visibility="collapsed", key=f"txt_{tok}_{bid}")
                            else:
                                new_text = st.text_input(f"txt_{bid}", value=blk.get("text",""),
                                    label_visibility="collapsed", key=f"txt_{tok}_{bid}")

                        st.markdown('</div>', unsafe_allow_html=True)

                    blk_copy = dict(blk)
                    blk_copy["class_name"] = new_type
                    blk_copy["text"] = new_text
                    blk_copy["keep"] = keep
                    edited.append(blk_copy)

                if st.button("✅ Terapkan Perubahan", type="primary"):
                    st.session_state["blocks"] = edited
                    st.success("Perubahan disimpan ke sesi.")

        # ── Tab: Preview Dokumen ─────────────────────────────────────────────
        with tab_prev:
            blocks = st.session_state.get("blocks")
            if blocks is None:
                st.info("Proses dokumen terlebih dahulu.")
            else:
                cfg = st.session_state["cfg"]
                h1c, h2c = cfg["heading1"], cfg["heading2"]
                a_map = {"Kiri":"left","Kanan":"right","Tengah":"center","Justify":"justify"}
                padding = (f'{cfg["margin_top"]*37.8:.0f}px {cfg["margin_right"]*37.8:.0f}px '
                          f'{cfg["margin_bottom"]*37.8:.0f}px {cfg["margin_left"]*37.8:.0f}px')

                # lebar halaman preview mengikuti orientasi (umpan balik visual)
                _landscape = cfg.get("page_orient", "Portrait") == "Landscape"
                page_px = 920 if _landscape else 700

                # aturan nomor halaman (sama dgn ekspor Word)
                _kept = [b for b in blocks if b.get("keep", True)]
                _has_h1 = any(b["class_name"] == "Heading1" and (b.get("text") or "").strip()
                              for b in _kept)
                _pnos = [(b.get("text") or "").strip() for b in _kept
                         if b["class_name"] == "Hallaman" and (b.get("text") or "").strip()]
                _page_num = _pnos[0] if _pnos else ""
                _pn_size = max(cfg["font_size"] - 2, 8)

                html = (f'<div style="background:white;max-width:{page_px}px;margin:auto;padding:{padding};'
                       f'box-shadow:0 4px 20px rgba(0,0,0,0.15);border-radius:4px;color:#1a1a1a;'
                       f'font-family:{cfg["font_family"]};font-size:{cfg["font_size"]}pt;">')

                # nomor halaman KANAN ATAS bila tidak ada Heading1
                if _page_num and not _has_h1:
                    html += (f'<p style="text-align:right;font-size:{_pn_size}pt;'
                             f'margin:0 0 6px 0;color:#1a1a1a;">{_page_num}</p>')

                for blk in blocks:
                    if not blk.get("keep", True):
                        continue
                    cname = blk["class_name"]
                    text = (blk.get("text") or "").strip()

                    if cname == "Hallaman":
                        continue   # ditangani terpisah (kanan-atas / tengah-bawah)
                    elif cname == "Heading1" and text:
                        al = a_map.get(h1c.get("align","Tengah"),"center")
                        bw = "bold" if h1c.get("bold") else "normal"
                        h1_html = text.replace("\n", "<br>")
                        html += (f'<p style="text-align:{al};font-weight:{bw};font-size:{h1c["size"]}pt;'
                                f'font-family:{h1c["font"]};margin:1em 0 0.4em 0;color:#1a1a1a;">{h1_html}</p>')
                    elif cname == "Heading2" and text:
                        al = a_map.get(h2c.get("align","Kiri"),"left")
                        bw = "bold" if h2c.get("bold") else "normal"
                        html += (f'<p style="text-align:{al};font-weight:{bw};font-size:{h2c["size"]}pt;'
                                f'font-family:{h2c["font"]};margin:0.8em 0 0.3em 0;color:#1a1a1a;">{text}</p>')
                    elif cname == "Paragraf" and text:
                        al = a_map.get(cfg.get("paragraph_align","Justify"),"justify")
                        html += (f'<p style="text-align:{al};text-indent:1.25cm;font-size:{cfg["font_size"]}pt;'
                                f'font-family:{cfg["font_family"]};margin:0 0 0.4em 0;color:#1a1a1a;">{text}</p>')
                    elif cname == "Point" and text:
                        al = a_map.get(cfg.get("paragraph_align","Justify"),"justify")
                        html += (f'<p style="text-align:{al};font-size:{cfg["font_size"]}pt;'
                                f'font-family:{cfg["font_family"]};margin:0 0 0.4em 0;color:#1a1a1a;">{text}</p>')
                    elif cname == "Caption" and text:
                        html += (f'<p style="text-align:center;font-style:italic;font-size:'
                                f'{max(cfg["font_size"]-1,8)}pt;margin:2px 0 10px 0;color:#3a3a3a;">{text}</p>')
                    elif cname == "Kode" and text:
                        code_html = text.replace("\n", "<br>")
                        html += (f'<p style="font-family:\'Courier New\';font-size:'
                                f'{max(cfg["font_size"]-1,8)}pt;margin:4px 0 8px 8px;color:#1a1a1a;'
                                f'background:#f4f4f4;padding:6px 8px;border-radius:4px;">{code_html}</p>')
                    elif cname in IMAGE_CLASSES:
                        uri = _crop_to_data_uri(blk["crop_corrected"])
                        html += (f'<div style="text-align:center;margin:8px 0;">'
                                f'<img src="{uri}" style="max-width:90%;"></div>')
                    elif cname in TABLE_CLASSES:
                        rows = blk.get("table_rows")
                        if not rows and text:
                            rows = [ln.split("\t") for ln in text.split("\n") if ln.strip()]
                        if rows:
                            ncol = max((len(r) for r in rows), default=1)
                            norm = [list(r)+[""]*(ncol-len(r)) for r in rows]
                            merged = []
                            for r in norm:
                                cs = [c.strip() for c in r]
                                ne = [k for k,c in enumerate(cs) if c]
                                if len(ne)==1 and merged:
                                    merged[-1][ne[0]] = (merged[-1][ne[0]]+" "+cs[ne[0]]).strip()
                                elif any(cs):
                                    merged.append(cs)
                            if merged:
                                html += (f'<table style="border-collapse:collapse;width:100%;'
                                        f'font-size:{cfg["font_size"]}pt;font-family:{cfg["font_family"]};'
                                        f'color:#1a1a1a;margin:6px 0;">')
                                for ri,row in enumerate(merged):
                                    html += "<tr>"
                                    tag = "th" if ri==0 else "td"
                                    wt = "font-weight:bold;" if ri==0 else ""
                                    for ci in range(ncol):
                                        val = row[ci] if ci < len(row) else ""
                                        html += (f'<{tag} style="border:1px solid #555;padding:3px 6px;'
                                                f'text-align:left;{wt}">{val}</{tag}>')
                                    html += "</tr>"
                                html += "</table>"
                        else:
                            uri = _crop_to_data_uri(blk["crop_corrected"])
                            html += (f'<div style="text-align:center;margin:8px 0;">'
                                    f'<img src="{uri}" style="max-width:90%;"></div>')

                # nomor halaman TENGAH BAWAH bila ada Heading1
                if _page_num and _has_h1:
                    html += (f'<p style="text-align:center;font-size:{_pn_size}pt;'
                             f'margin:14px 0 0 0;color:#1a1a1a;">{_page_num}</p>')
                html += "</div>"
                st.markdown(html, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="welcome-card">
            <h3>👆 Pilih Sumber Gambar untuk Memulai</h3>
            <p>Gunakan tombol <strong>📷 Foto</strong> atau <strong>📁 Browse</strong> untuk memulai.</p>
            <br>
            <p style="font-size:0.85rem; color:#888;">
                Pipeline: Kamera/File → U-Net Segmentasi (11 class) → Ekstrak Blok →
                EasyOCR per-blok → Editor → Ekspor .docx
            </p>
        </div>
        """, unsafe_allow_html=True)

    # ── Save / Export ────────────────────────────────────────────────────────
    if st.session_state.get("trigger_save") and st.session_state["blocks"]:
        st.session_state["trigger_save"] = False
        cfg = st.session_state["cfg"]
        pr = st.session_state.get("proc_result")
        source_w = pr["corrected"].shape[1] if pr is not None else None

        with st.spinner("💾 Membuat dokumen Word..."):
            doc = exp.build(st.session_state["blocks"], cfg, source_width_px=source_w)
            data = exp.to_bytes(doc)

        st.divider()
        st.success("✅ Dokumen siap diunduh!")
        st.download_button(
            label="⬇️  Unduh Dokumen (.docx)", data=data,
            file_name="hasil_scan_dokumen.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            type="primary", use_container_width=True,
        )


if __name__ == "__main__":
    main()
