"""Aplikasi Streamlit untuk klasifikasi penyakit daun tomat."""
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from fitur_tomat import ekstrak_fitur

st.set_page_config(
    page_title="Klasifikasi Penyakit Daun Tomat",
    page_icon="🍅",
    layout="centered",
)

BASE_DIR = Path(__file__).resolve().parent
LOKASI_MODEL = BASE_DIR / "model_tomat.joblib"


@st.cache_resource(show_spinner="Memuat model klasifikasi...")
def muat_paket(lokasi_model: str):
    """Memuat paket model satu kali selama sesi aplikasi."""
    paket = joblib.load(lokasi_model)
    kunci_wajib = {"model", "label_encoder", "nama_model", "kelas", "konfigurasi_fitur"}
    kurang = kunci_wajib.difference(paket.keys())
    if kurang:
        raise KeyError(f"Paket model tidak memiliki komponen: {sorted(kurang)}")
    if not hasattr(paket["model"], "predict_proba"):
        raise TypeError("Model tidak mendukung predict_proba().")
    return paket


def nama_kelas_tampil(label: str) -> str:
    """Rapikan label dataset agar nyaman dibaca di antarmuka."""
    label = str(label).replace("Tomato___", "").replace("Tomato_", "")
    return label.replace("_", " ").strip()


def prediksi(gambar_pil: Image.Image, paket: dict):
    """Kembalikan daftar (label, probabilitas), dari tertinggi ke terendah."""
    fitur = ekstrak_fitur(gambar_pil).reshape(1, -1)
    konfigurasi = paket["konfigurasi_fitur"]
    panjang = konfigurasi.get("feature_length", konfigurasi.get("panjang_fitur"))
    if panjang is None:
        raise KeyError("Konfigurasi model tidak menyimpan feature_length.")
    if fitur.shape[1] != int(panjang):
        raise ValueError(
            f"Panjang fitur gambar ({fitur.shape[1]}) tidak sama dengan model ({panjang})."
        )

    model = paket["model"]
    label_encoder = paket["label_encoder"]
    probabilitas = model.predict_proba(fitur)[0]
    kelas_model = np.asarray(model.classes_)
    if len(kelas_model) != len(probabilitas):
        raise ValueError("Jumlah kelas model tidak cocok dengan kolom probabilitas.")

    hasil = []
    for kode_kelas, skor in zip(kelas_model, probabilitas):
        # Model paket ini dilatih menggunakan LabelEncoder, sehingga classes_ berisi kode integer.
        label = label_encoder.inverse_transform([int(kode_kelas)])[0]
        hasil.append((str(label), float(skor)))
    return sorted(hasil, key=lambda item: item[1], reverse=True)


st.title("🍅 Klasifikasi Penyakit Daun Tomat")
st.caption(
    "Unggah satu foto daun tomat untuk memperoleh prediksi kategori berdasarkan model Machine Learning."
)
st.info(
    "Aplikasi ini mengklasifikasikan gambar ke salah satu kelas yang dipelajari. "
    "Gambar di luar kategori dataset, kondisi pencahayaan ekstrem, atau foto yang kurang jelas "
    "dapat menghasilkan prediksi yang tidak tepat. Hasil bukan diagnosis agronomis yang pasti."
)

if not LOKASI_MODEL.exists():
    st.error("File model_tomat.joblib tidak ditemukan. Letakkan file model di folder yang sama dengan app_tomat.py.")
    st.stop()

try:
    paket = muat_paket(str(LOKASI_MODEL))
except Exception as exc:
    st.error(f"Model gagal dimuat: {exc}")
    st.caption("Pastikan dependensi dan versi scikit-learn sesuai dengan requirements.txt.")
    st.stop()

st.write(f"**Model:** {paket['nama_model']} · **Jumlah kelas:** {len(paket['kelas'])}")

berkas = st.file_uploader(
    "Pilih foto daun tomat",
    type=["jpg", "jpeg", "png"],
    help="Gunakan foto yang memperlihatkan satu daun dengan jelas.",
)

if berkas is not None:
    if berkas.size > 10 * 1024 * 1024:
        st.error("Ukuran file melebihi 10 MB. Pilih gambar yang lebih kecil.")
        st.stop()
    try:
        gambar = Image.open(berkas).convert("RGB")
        st.image(gambar, caption="Gambar yang diunggah", use_container_width=True)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"Gambar tidak dapat dibaca: {exc}")
        st.stop()

    if st.button("🔍 Prediksi penyakit", type="primary", use_container_width=True):
        try:
            with st.spinner("Mengekstrak fitur dan menjalankan klasifikasi..."):
                hasil = prediksi(gambar, paket)
            label_utama, skor_utama = hasil[0]
            st.success(f"Prediksi utama: **{nama_kelas_tampil(label_utama)}**")
            st.metric("Probabilitas model untuk kelas teratas", f"{skor_utama:.1%}")
            st.subheader("Tiga prediksi teratas")
            for label, skor in hasil[:3]:
                st.write(f"**{nama_kelas_tampil(label)}** — {skor:.1%}")
                st.progress(min(max(skor, 0.0), 1.0))
        except Exception as exc:
            st.error(f"Prediksi gagal: {exc}")
