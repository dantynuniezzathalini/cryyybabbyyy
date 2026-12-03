"""
app.py - Aplikasi Streamlit: Klasifikasi Suara Tangisan Bayi
Jalankan:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import joblib
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

import audio_utils as au

MODEL_DIR = Path(__file__).parent / "models"
MAX_LOAD_SECONDS = 30  # batasi durasi audio yang diproses

st.set_page_config(page_title="Deteksi Tangisan Bayi", page_icon="👶", layout="wide")


# --------------------------------------------------------------------------
# Loader
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model ...")
def load_artifacts():
    meta_path = MODEL_DIR / "metadata.json"
    if not meta_path.exists():
        return None
    art = {
        "meta": json.loads(meta_path.read_text()),
        "le": joblib.load(MODEL_DIR / "label_encoder.joblib"),
        "models": {},
        "dtw": None,
    }
    for name, fn in (("SVM", "svm_model.joblib"), ("Random Forest", "rf_model.joblib")):
        if (MODEL_DIR / fn).exists():
            art["models"][name] = joblib.load(MODEL_DIR / fn)
    dtw_path = MODEL_DIR / "dtw_refs.npz"
    if dtw_path.exists():
        z = np.load(dtw_path)
        n = len([k for k in z.files if k.startswith("s")])
        art["dtw"] = {"labels": z["labels"], "refs": [z[f"s{i}"] for i in range(n)]}
    return art


def id_label(tag: str) -> str:
    return au.tag_to_indonesian(tag)


# --------------------------------------------------------------------------
# Prediksi
# --------------------------------------------------------------------------
def predict(path: str, model_name: str, art: dict) -> pd.Series:
    """Kembalikan Series skor per kelas (Indonesia), diurutkan menurun."""
    classes = art["le"].classes_
    names = [id_label(t) for t in classes]

    if model_name in ("SVM", "Random Forest"):
        feats = au.extract_mfcc(path, duration=MAX_LOAD_SECONDS).reshape(1, -1)
        proba = art["models"][model_name].predict_proba(feats)[0]
        return pd.Series(proba, index=names).sort_values(ascending=False)

    # DTW: skor relatif dari kebalikan jarak
    q = au.mfcc_sequence(path, duration=MAX_LOAD_SECONDS)
    d = au.dtw_class_distances(q, art["dtw"]["refs"], art["dtw"]["labels"])
    inv = np.array([1.0 / (d[c] + 1e-9) for c in range(len(classes))])
    return pd.Series(inv / inv.sum(), index=names).sort_values(ascending=False)


def plot_audio(path: str):
    y, sr = librosa.load(path, sr=au.TARGET_SR, mono=True, duration=MAX_LOAD_SECONDS)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3))
    librosa.display.waveshow(y, sr=sr, ax=ax[0], color="#4C78A8")
    ax[0].set_title("Waveform"); ax[0].set_xlabel("Waktu (detik)")
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    img = librosa.display.specshow(S, sr=sr, x_axis="time", y_axis="hz", ax=ax[1])
    ax[1].set_title("Spektrogram"); fig.colorbar(img, ax=ax[1], format="%+2.0f dB")
    fig.tight_layout()
    return fig


def save_temp(data: bytes, suffix: str) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(data)
        return f.name


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
art = load_artifacts()

st.sidebar.title("👶 Deteksi Tangisan Bayi")
st.sidebar.caption("Klasifikasi penyebab tangisan bayi dari suara.")

if art is None:
    st.error("Model belum ditemukan di folder `models/`.")
    st.markdown(
        "Jalankan dulu training (sekali saja), lalu commit folder `models/`:\n"
        "```bash\npython train_model.py --data-dir data_audio\n```"
    )
    st.stop()

available = list(art["models"].keys()) + (["DTW"] if art["dtw"] else [])
model_name = st.sidebar.selectbox("Model", available, index=0)
compare_all = st.sidebar.checkbox("Bandingkan semua model", value=False)
st.sidebar.divider()
st.sidebar.markdown("**Kelas yang dikenali**")
for tag in art["le"].classes_:
    st.sidebar.markdown(f"- `{tag}` → {id_label(tag)}")
st.sidebar.divider()
st.sidebar.warning(
    "Aplikasi ini hanya alat bantu edukasi/penelitian, **bukan** alat diagnosis medis. "
    "Jika bayi sakit atau tangisan tidak reda, segera hubungi tenaga kesehatan."
)

tab_pred, tab_eval, tab_about = st.tabs(["🎙️ Prediksi", "📊 Performa Model", "ℹ️ Tentang"])

# --------------------------------------------------------------------------
# Tab Prediksi
# --------------------------------------------------------------------------
with tab_pred:
    st.header("Prediksi dari audio")
    src = st.radio("Sumber audio", ["Unggah file", "Rekam langsung"], horizontal=True)

    audio_bytes, suffix = None, ".wav"
    if src == "Unggah file":
        up = st.file_uploader("Pilih file audio", type=["wav", "mp3", "flac", "ogg", "m4a"])
        if up is not None:
            audio_bytes, suffix = up.getvalue(), Path(up.name).suffix or ".wav"
    else:
        if hasattr(st, "audio_input"):
            rec = st.audio_input("Klik untuk merekam suara bayi")
            if rec is not None:
                audio_bytes, suffix = rec.getvalue(), ".wav"
        else:
            st.info("Versi Streamlit Anda belum mendukung perekaman. Upgrade ke >= 1.40.")

    if audio_bytes:
        st.audio(audio_bytes)
        tmp = save_temp(audio_bytes, suffix)
        try:
            with st.spinner("Memproses audio ..."):
                fig = plot_audio(tmp)
                st.pyplot(fig); plt.close(fig)

                if compare_all:
                    rows = {}
                    for m in available:
                        s = predict(tmp, m, art)
                        rows[m] = {"Prediksi": s.index[0], "Skor": s.iloc[0]}
                    comp = pd.DataFrame(rows).T
                    st.subheader("Perbandingan model")
                    st.dataframe(comp)
                    st.caption("Skor SVM/RF = probabilitas; skor DTW = skor relatif dari kebalikan jarak.")

                scores = predict(tmp, model_name, art)
            top = scores.index[0]
            c1, c2 = st.columns([1, 2])
            with c1:
                st.metric(f"Prediksi ({model_name})", top, f"{scores.iloc[0]*100:.1f}%")
                if scores.iloc[0] < 0.5:
                    st.info("Keyakinan model rendah — hasil sebaiknya tidak dijadikan patokan.")
            with c2:
                st.bar_chart(scores.rename("Skor"), horizontal=True)
            with st.expander("Tabel skor lengkap"):
                st.dataframe(scores.round(4).to_frame("Skor"))
        except Exception as e:  # noqa: BLE001
            st.error(f"Gagal memproses audio: {e}")
        finally:
            os.unlink(tmp)

# --------------------------------------------------------------------------
# Tab Performa
# --------------------------------------------------------------------------
with tab_eval:
    st.header("Performa pada data uji")
    meta = art["meta"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Total sampel", meta["n_samples"])
    c2.metric("Data latih", meta["n_train"])
    c3.metric("Data uji", meta["n_test"])

    res = meta["results"]
    summary = pd.DataFrame({
        k: {"Accuracy": v["accuracy"], "Precision (macro)": v["precision_macro"],
            "Recall (macro)": v["recall_macro"], "F1 (macro)": v["f1_macro"]}
        for k, v in res.items()
    }).T
    st.dataframe(summary.style.format("{:.4f}"))
    st.bar_chart(summary)

    pick = st.selectbox("Confusion matrix untuk", list(res.keys()))
    cm = np.array(res[pick]["confusion_matrix"])
    labels = [id_label(t) for t in meta["classes"]]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Label sebenarnya"); ax.set_title(pick)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)

    with st.expander("Classification report"):
        rep = pd.DataFrame(res[pick]["report"]).T
        idx_map = {str(i): f"{t} - {id_label(t)}" for i, t in enumerate(meta["classes"])}
        st.dataframe(rep.rename(index=idx_map).round(3))

# --------------------------------------------------------------------------
# Tab Tentang
# --------------------------------------------------------------------------
with tab_about:
    st.header("Tentang aplikasi")
    st.markdown(
        """
**Alur:** audio → preprocessing (high-pass 150 Hz, normalisasi, pre-emphasis) →
ekstraksi MFCC → klasifikasi.

| Model | Fitur | Keterangan |
|---|---|---|
| SVM (RBF) | mean + std 40 MFCC (80 dimensi) | `C=10`, `class_weight=balanced` |
| Random Forest | mean + std 40 MFCC (80 dimensi) | 300 pohon |
| DTW | urutan 12 MFCC per frame | rata-rata jarak ke referensi tiap kelas |

**Kelas:** lapar, perlu sendawa, sakit perut, tidak nyaman, lelah, kesepian,
dingin/panas, dan takut.

**Catatan:** hasil dapat dipengaruhi kualitas rekaman, noise latar, dan usia bayi.
Gunakan rekaman ± 5–10 detik yang jelas.
        """
    )
