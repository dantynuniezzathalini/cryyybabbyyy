"""
audio_utils.py
==============
Fungsi-fungsi bersama untuk preprocessing audio & ekstraksi fitur.
Dipakai oleh `train_model.py` (training) dan `app.py` (Streamlit)
agar fitur saat training dan saat prediksi IDENTIK.

Semua parameter diambil dari notebook asli (bayi_nangis.ipynb).
"""
from __future__ import annotations

import numpy as np
import librosa
from librosa.sequence import dtw
from scipy.signal import butter, sosfiltfilt, lfilter

# --------------------------------------------------------------------------
# Label & metadata
# --------------------------------------------------------------------------
TAG_MAP = {
    "hu": "Hungry",
    "bu": "Needs to burp",
    "bp": "Belly pain",
    "dc": "Discomfort",
    "ti": "Tired",
    "lo": "Lonely",
    "ch": "Cold/hot",
    "sc": "Scared",
}

KELAS_ID = {
    "Hungry": "Lapar",
    "Needs to burp": "Perlu sendawa",
    "Belly pain": "Sakit perut",
    "Discomfort": "Tidak nyaman",
    "Tired": "Lelah",
    "Lonely": "Kesepian",
    "Cold/hot": "Dingin/panas",
    "Scared": "Takut",
}

AGE_MAP = {
    "04": "0-4 minggu",
    "48": "4-8 minggu",
    "26": "2-6 bulan",
    "72": "7 bulan-2 tahun",
    "22": ">2 tahun",
}

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def tag_to_indonesian(tag: str) -> str:
    """'hu' -> 'Lapar'."""
    return KELAS_ID[TAG_MAP[tag]]


# --------------------------------------------------------------------------
# Parameter fitur MFCC (untuk SVM & Random Forest)
# --------------------------------------------------------------------------
TARGET_SR = 22050
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512

# --------------------------------------------------------------------------
# Parameter preprocessing + DTW
# --------------------------------------------------------------------------
SR = 16000
UKURAN_FRAME = 512
JARAK_FRAME = 256
DTW_N_MFCC = 13
DTW_N_FFT = 1024
DTW_HOP = 512
DTW_BAND = 0.25

_FILTER_HIGHPASS = butter(4, 150, btype="highpass", fs=SR, output="sos")


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
def load_wav(path, sr: int = SR, duration: float | None = None) -> np.ndarray:
    audio, _ = librosa.load(path, sr=sr, mono=True, duration=duration)
    return audio


def bersihkan_audio(audio: np.ndarray) -> np.ndarray:
    """High-pass 150 Hz -> normalisasi -> pre-emphasis."""
    if len(audio) > 30:  # sosfiltfilt butuh sinyal yang cukup panjang
        audio = sosfiltfilt(_FILTER_HIGHPASS, audio)
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    audio = lfilter([1, -0.97], [1], audio)
    return audio


def baca_audio_bersih(path, duration: float | None = None) -> np.ndarray:
    return bersihkan_audio(load_wav(path, sr=SR, duration=duration))


def deteksi_audio_aktif(audio: np.ndarray, ambang: float = 0.15) -> np.ndarray:
    """Mask frame yang aktif (energi RMS di atas ambang relatif)."""
    energi = librosa.feature.rms(
        y=audio, frame_length=UKURAN_FRAME, hop_length=JARAK_FRAME
    )[0]
    aktif = energi > ambang * energi.max()
    if aktif.sum() < 5:
        aktif[:] = True
    return aktif


# --------------------------------------------------------------------------
# Fitur untuk SVM / Random Forest  (mean + std MFCC -> 80 dimensi)
# --------------------------------------------------------------------------
def extract_mfcc(path, duration: float | None = None) -> np.ndarray:
    y_signal, _ = librosa.load(path, sr=TARGET_SR, mono=True, duration=duration)
    if y_signal.size == 0:
        raise ValueError("Audio kosong")

    if len(y_signal) < N_FFT:
        y_signal = np.pad(y_signal, (0, N_FFT - len(y_signal)))

    mfcc = librosa.feature.mfcc(
        y=y_signal, sr=TARGET_SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    feats = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])
    return feats.astype(np.float32)


# --------------------------------------------------------------------------
# DTW
# --------------------------------------------------------------------------
def mfcc_sequence(path, duration: float | None = None) -> np.ndarray:
    """MFCC sebagai urutan frame (12 x T), sudah dinormalisasi per koefisien."""
    audio = baca_audio_bersih(path, duration=duration)
    if len(audio) < DTW_N_FFT:
        audio = np.pad(audio, (0, DTW_N_FFT - len(audio)))
    m = librosa.feature.mfcc(
        y=audio, sr=SR, n_mfcc=DTW_N_MFCC, n_fft=DTW_N_FFT, hop_length=DTW_HOP
    )
    m = m[1:]  # buang koefisien ke-0 (energi)
    m = (m - m.mean(axis=1, keepdims=True)) / (m.std(axis=1, keepdims=True) + 1e-8)
    return m.astype(np.float32)


def jarak_dtw(a: np.ndarray, b: np.ndarray) -> float:
    D, wp = dtw(X=a, Y=b, metric="euclidean",
                global_constraints=True, band_rad=DTW_BAND)
    return float(D[-1, -1] / len(wp))


def dtw_class_distances(query: np.ndarray, refs: list[np.ndarray],
                        ref_labels: np.ndarray) -> dict[int, float]:
    """Rata-rata jarak DTW query ke setiap kelas -> {id_kelas: jarak}."""
    jarak = np.array([jarak_dtw(query, r) for r in refs])
    return {int(c): float(jarak[ref_labels == c].mean())
            for c in np.unique(ref_labels)}
