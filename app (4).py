"""Streamlit app: klasifikasi tangisan bayi (SVM + MFCC).

Fitur & parameter HARUS sama dengan yang dipakai saat training di notebook
(extract_mfcc: sr=22050, n_mfcc=40, n_fft=2048, hop=512, mean+std -> 80 fitur).
"""
import tempfile
from pathlib import Path

import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------- Konfigurasi ---------------------------------
MODEL_PATH = Path("model/svm_pipeline.joblib")
ENCODER_PATH = Path("model/label_encoder.joblib")

TARGET_SR = 22050
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512

TAG_MAP = {
    "hu": "Hungry", "bu": "Needs to burp", "bp": "Belly pain", "dc": "Discomfort",
    "ti": "Tired", "lo": "Lonely", "ch": "Cold/hot", "sc": "Scared",
}
KELAS_ID = {
    "Hungry": "Lapar", "Needs to burp": "Perlu sendawa", "Belly pain": "Sakit perut",
    "Discomfort": "Tidak nyaman", "Tired": "Lelah", "Lonely": "Kesepian",
    "Cold/hot": "Dingin/panas", "Scared": "Takut",
}
SARAN = {
    "Lapar": "Coba tawarkan ASI/susu; perhatikan jadwal menyusu terakhir.",
    "Perlu sendawa": "Tegakkan bayi di bahu dan tepuk punggungnya perlahan.",
    "Sakit perut": "Cek tanda kolik/kembung; pijat perut lembut searah jarum jam. Konsultasi bila berlanjut.",
    "Tidak nyaman": "Periksa popok, posisi tidur, dan pakaian yang menekan/gatal.",
    "Lelah": "Redupkan lampu, kurangi bising, bantu bayi tidur.",
    "Kesepian": "Gendong, ajak bicara, atau beri kontak kulit.",
    "Dingin/panas": "Cek suhu ruangan dan lapisan pakaian bayi.",
    "Takut": "Tenangkan dengan dekapan dan suara lembut; kurangi rangsangan mendadak.",
}


# ----------------------------- Model & fitur -------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, encoder


def load_signal(path: str) -> np.ndarray:
    y, _ = librosa.load(path, sr=TARGET_SR, mono=True)
    if y.size == 0:
        raise ValueError("Audio kosong")
    if len(y) < N_FFT:  # hindari sinyal terlalu pendek untuk STFT
        y = np.pad(y, (0, N_FFT - len(y)))
    return y


def extract_features(y: np.ndarray) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=y, sr=TARGET_SR, n_mfcc=N_MFCC,
                                n_fft=N_FFT, hop_length=HOP_LENGTH)
    feats = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    return feats.astype(np.float32).reshape(1, -1)


def predict(model, encoder, feats):
    proba = model.predict_proba(feats)[0]
    # urutan kolom proba = model.classes_ (indeks hasil LabelEncoder)
    tags = encoder.inverse_transform(model.classes_.astype(int))
    names = [KELAS_ID[TAG_MAP[t]] for t in tags]
    return pd.Series(proba, index=names).sort_values(ascending=False)


def plot_signal(y):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3))
    librosa.display.waveshow(y, sr=TARGET_SR, ax=ax[0])
    ax[0].set_title("Waveform")
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    img = librosa.display.specshow(S, sr=TARGET_SR, x_axis="time", y_axis="hz", ax=ax[1])
    ax[1].set_title("Spektrogram")
    fig.colorbar(img, ax=ax[1], format="%+2.0f dB")
    fig.tight_layout()
    return fig


def analyze(audio_bytes: bytes, suffix: str):
    model, encoder = load_model()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    try:
        y = load_signal(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    hasil = predict(model, encoder, extract_features(y))
    top, conf = hasil.index[0], hasil.iloc[0]

    st.success(f"Prediksi: **{top}**  (keyakinan {conf:.1%})")
    st.info(SARAN[top])
    st.caption(f"Durasi audio: {len(y) / TARGET_SR:.1f} detik")

    st.subheader("Probabilitas tiap kelas")
    st.bar_chart(hasil.rename("peluang"))
    with st.expander("Waveform & spektrogram"):
        fig = plot_signal(y)
        st.pyplot(fig)
        plt.close(fig)


# ----------------------------- UI ------------------------------------------
st.set_page_config(page_title="Deteksi Tangisan Bayi", page_icon="👶", layout="centered")
st.title("👶 Deteksi Penyebab Tangisan Bayi")
st.write("Unggah atau rekam suara tangisan bayi, model SVM berbasis MFCC akan "
         "memperkirakan penyebabnya (8 kelas).")

if not (MODEL_PATH.exists() and ENCODER_PATH.exists()):
    st.error("File model tidak ditemukan. Jalankan `export_model.py` (sel di notebook) "
             "lalu simpan hasilnya ke folder `model/`.")
    st.stop()

tab_upload, tab_rekam = st.tabs(["📁 Unggah file", "🎙️ Rekam langsung"])

with tab_upload:
    f = st.file_uploader("Pilih file audio", type=["wav", "mp3", "ogg", "flac", "m4a"])
    if f is not None:
        st.audio(f)
        if st.button("Analisis", key="btn_upload", type="primary"):
            with st.spinner("Menganalisis..."):
                try:
                    analyze(f.getvalue(), Path(f.name).suffix or ".wav")
                except Exception as e:
                    st.error(f"Gagal memproses audio: {e}")

with tab_rekam:
    rec = st.audio_input("Rekam suara tangisan")
    if rec is not None:
        if st.button("Analisis", key="btn_rec", type="primary"):
            with st.spinner("Menganalisis..."):
                try:
                    analyze(rec.getvalue(), ".wav")
                except Exception as e:
                    st.error(f"Gagal memproses audio: {e}")

st.divider()
st.caption("⚠️ Hasil hanyalah perkiraan dari model machine learning (dilatih dari ±284 klip "
           "hasil augmentasi) dan bukan diagnosis medis. Jika bayi sakit atau terus menangis, "
           "segera hubungi tenaga kesehatan.")
