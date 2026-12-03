"""
train_model.py
==============
Melatih model SVM, Random Forest, dan menyiapkan referensi DTW dari dataset
suara tangisan bayi, lalu menyimpan semuanya ke folder `models/`.

Jalankan SEKALI (lokal / Colab), lalu commit isi folder `models/` ke GitHub
supaya aplikasi Streamlit tidak perlu training ulang.

Contoh:
    python train_model.py --data-dir data_audio
    python train_model.py --zip data_audio.zip
    python train_model.py --data-dir data_audio --skip-dtw      # lebih cepat
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from tqdm.auto import tqdm

import audio_utils as au

RANDOM_STATE = 42


# --------------------------------------------------------------------------
def collect_records(data_dir: Path) -> pd.DataFrame:
    """Baca folder kelas berpola <tag>_aug (hu_aug, bu_aug, dst.)."""
    search_dir = data_dir
    if (data_dir / "Audio_augmentation").is_dir():
        search_dir = data_dir / "Audio_augmentation"

    records = []
    for class_dir in sorted(search_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        name = class_dir.name.lower()
        if not name.endswith("_aug"):
            continue
        tag = name[:-4]
        if tag not in au.TAG_MAP:
            print(f"[skip] folder kelas tidak dikenal: {class_dir.name}")
            continue
        for p in class_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in au.AUDIO_EXTENSIONS:
                records.append({"file_path": str(p.resolve()), "tag": tag,
                                "label": au.TAG_MAP[tag], "filename": p.name})
    df = pd.DataFrame(records)
    if df.empty:
        raise SystemExit(f"Tidak ada audio ditemukan di {search_dir.resolve()} "
                         "(butuh folder berpola *_aug).")
    return df


def metrics(y_true, y_pred, n_classes) -> dict:
    labels = np.arange(n_classes)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "report": classification_report(y_true, y_pred, labels=labels,
                                        output_dict=True, zero_division=0),
    }


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data_audio", help="Folder dataset")
    ap.add_argument("--zip", default=None, help="File zip dataset (opsional)")
    ap.add_argument("--out-dir", default="models", help="Folder output model")
    ap.add_argument("--test-size", type=float, default=0.20)
    ap.add_argument("--skip-dtw", action="store_true", help="Lewati DTW")
    ap.add_argument("--dtw-refs-per-class", type=int, default=15,
                    help="Jumlah referensi DTW per kelas yang disimpan")
    args = ap.parse_args()

    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        if args.zip and Path(args.zip).exists():
            print(f"Mengekstrak {args.zip} ...")
            with zipfile.ZipFile(args.zip) as z:
                z.extractall(data_dir)
        else:
            raise SystemExit(f"Folder dataset '{data_dir}' tidak ada. "
                             "Gunakan --data-dir atau --zip.")

    # 1. Kumpulkan file ------------------------------------------------------
    df = collect_records(data_dir)
    print(f"Total file audio: {len(df)}")
    print(df["label"].value_counts().to_string(), "\n")

    # 2. Ekstraksi fitur MFCC (SVM & RF) -------------------------------------
    rows, ok_idx, errors = [], [], []
    for idx, r in tqdm(df.iterrows(), total=len(df), desc="Ekstraksi MFCC"):
        try:
            rows.append(au.extract_mfcc(r["file_path"]))
            ok_idx.append(idx)
        except Exception as e:  # noqa: BLE001
            errors.append((r["file_path"], str(e)))
    if errors:
        print(f"{len(errors)} file gagal dibaca, contoh: {errors[:3]}")

    df = df.loc[ok_idx].reset_index(drop=True)
    X = np.vstack(rows)

    le = LabelEncoder()
    y = le.fit_transform(df["tag"].to_numpy())
    n_classes = len(le.classes_)
    if pd.Series(y).value_counts().min() < 2:
        raise SystemExit("Ada kelas dengan < 2 file; stratified split tidak bisa.")

    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=args.test_size,
        random_state=RANDOM_STATE, stratify=y)
    X_train, X_test, y_train, y_test = X[idx_train], X[idx_test], y[idx_train], y[idx_test]
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")

    results: dict[str, dict] = {}

    # 3. SVM -----------------------------------------------------------------
    print("\nMelatih SVM ...")
    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(kernel="rbf", C=10, gamma="scale", probability=True,
                           class_weight="balanced", random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train)
    results["SVM"] = metrics(y_test, svm.predict(X_test), n_classes)
    joblib.dump(svm, out_dir / "svm_model.joblib", compress=3)

    # 4. Random Forest -------------------------------------------------------
    print("Melatih Random Forest ...")
    rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE,
                                class_weight="balanced", n_jobs=-1,
                                max_features="sqrt").fit(X_train, y_train)
    results["Random Forest"] = metrics(y_test, rf.predict(X_test), n_classes)
    joblib.dump(rf, out_dir / "rf_model.joblib", compress=3)

    # 5. DTW (referensi per kelas) -------------------------------------------
    dtw_info = None
    if not args.skip_dtw:
        print("\nMenyiapkan DTW ...")
        rng = np.random.RandomState(RANDOM_STATE)
        ref_idx = []
        for c in range(n_classes):
            cand = idx_train[y_train == c]
            k = min(args.dtw_refs_per_class, len(cand))
            ref_idx.extend(rng.choice(cand, size=k, replace=False).tolist())
        ref_idx = np.array(ref_idx)
        ref_labels = y[ref_idx]

        refs = [au.mfcc_sequence(df.loc[i, "file_path"])
                for i in tqdm(ref_idx, desc="Sekuens referensi")]
        test_seqs = [au.mfcc_sequence(df.loc[i, "file_path"])
                     for i in tqdm(idx_test, desc="Sekuens uji")]

        preds = []
        for q in tqdm(test_seqs, desc="DTW evaluasi"):
            d = au.dtw_class_distances(q, refs, ref_labels)
            preds.append(min(d, key=d.get))
        results["DTW"] = metrics(y_test, np.array(preds), n_classes)

        np.savez_compressed(out_dir / "dtw_refs.npz", labels=ref_labels,
                            **{f"s{i}": s for i, s in enumerate(refs)})
        dtw_info = {"refs_per_class": args.dtw_refs_per_class,
                    "n_refs": int(len(refs))}

    # 6. Simpan metadata -----------------------------------------------------
    joblib.dump(le, out_dir / "label_encoder.joblib")
    meta = {
        "classes": le.classes_.tolist(),
        "tag_map": au.TAG_MAP,
        "kelas_id": au.KELAS_ID,
        "n_samples": int(len(y)),
        "n_train": int(len(idx_train)),
        "n_test": int(len(idx_test)),
        "dtw": dtw_info,
        "results": results,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

    summary = pd.DataFrame({k: {m: v[m] for m in
                                ("accuracy", "precision_macro", "recall_macro", "f1_macro")}
                            for k, v in results.items()}).T
    print("\n=== Ringkasan performa (data uji) ===")
    print(summary.round(4).to_string())
    print(f"\nModel tersimpan di: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
