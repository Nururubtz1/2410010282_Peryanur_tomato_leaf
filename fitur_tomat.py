"""Ekstraksi fitur HOG + histogram HSV untuk klasifikasi daun tomat.

Fungsi di modul ini digunakan bersama oleh notebook training dan aplikasi Streamlit.
Jangan mengubah konfigurasi setelah model dilatih tanpa melatih ulang model.
"""

import numpy as np
from PIL import Image
from skimage.transform import resize
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog

UKURAN = (128, 128)
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)
JUMLAH_BIN_HSV = 16
RENTANG_HSV = (0.0, 1.0)


def baca_rgb(sumber):
    """Baca path atau objek PIL menjadi array RGB uint8 tiga kanal."""
    if isinstance(sumber, Image.Image):
        return np.asarray(sumber.convert("RGB"))
    with Image.open(sumber) as im:
        return np.asarray(im.convert("RGB"))


def ekstrak_fitur_dari_array(img_rgb):
    """Ekstrak HOG dan histogram HSV dari array RGB; hasil berupa float32 1D."""
    arr = np.asarray(img_rgb)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError("Gambar harus berupa array grayscale, RGB, atau RGBA.")

    # Konversi konsisten melalui PIL agar grayscale/RGBA ditangani seperti inferensi.
    arr = np.asarray(Image.fromarray(arr.astype(np.uint8)).convert("RGB"))
    img = resize(arr, UKURAN, anti_aliasing=True, preserve_range=False)

    abu = rgb2gray(img)
    fitur_hog = hog(
        abu,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        feature_vector=True,
    )

    hsv = rgb2hsv(img)
    hist = [
        np.histogram(hsv[..., kanal], bins=JUMLAH_BIN_HSV, range=RENTANG_HSV)[0]
        for kanal in range(3)
    ]
    fitur_hsv = np.concatenate(hist).astype(np.float64)
    fitur_hsv /= fitur_hsv.sum() + 1e-8

    fitur = np.concatenate([fitur_hog, fitur_hsv]).astype(np.float32)
    if not np.isfinite(fitur).all():
        raise ValueError("Ekstraksi fitur menghasilkan NaN atau infinity.")
    return fitur


def ekstrak_fitur(sumber):
    """Ekstrak fitur dari path file atau objek PIL.Image."""
    return ekstrak_fitur_dari_array(baca_rgb(sumber))
