# Modeling — Pembangunan Model Klasifikasi

Tahap *Modeling* pada `train_model.py` mencakup pemilihan algoritma klasifikasi, skema validasi silang berkelompok bebas kebocoran data (*leak-free cross-validation*), pelatihan model final, serta penyimpanan artefak model.

## 6.1 Algoritma Random Forest

Model klasifikasi yang digunakan adalah **`RandomForestClassifier`** dari scikit-learn {cite}`scikitlearn`. Random Forest membangun ansambel banyak pohon keputusan (*decision trees*) melalui *bootstrap aggregating* dan pemilihan acak fitur pada setiap percabangan.

Alasan pemilihan Random Forest untuk proyek ini:
1. **Efektif untuk Data Tabular Berdimensi Ringkas**: Stabil dan tangguh pada matriks fitur berukuran $176 \times 16$.
2. **Tidak Memerlukan Normalisasi Skala Fitur**: Pemisahan cabang pohon didasarkan pada ambang nilai tiap fitur, sehingga perbedaan skala antara `centroid_mean` (ratusan hingga ribuan Hz) dan `rms_mean` / `zcr_mean` (di bawah 1) tidak memerlukan *feature scaling*.
3. **Regularisasi Alami terhadap Overfitting**: Penggunaan 200 pohon keputusan serta pembatasan jumlah sampel minimum per daun (`min_samples_leaf=4`) mencegah pohon menghafal derau individual.
4. **Inferensi Cepat untuk Aplikasi Real-Time**: Prediksi kelas dan probabilitas (`predict` & `predict_proba`) berjalan sangat cepat pada pembaruan jendela mikrofon tiap 2 detik.

## 6.2 Konfigurasi Hyperparameter Model

Konfigurasi `RandomForestClassifier` yang ditetapkan pada `train_model.py` dan tercatat di `models/model_metadata.json` adalah:

| Parameter | Nilai | Keterangan |
|---|---:|---|
| `n_estimators` | `200` | Jumlah pohon keputusan (*decision trees*) di dalam hutan |
| `max_depth` | `None` | Kedalaman pohon dibiarkan tumbuh penuh hingga batas daun |
| `max_features` | `"sqrt"` | Jumlah fitur acak yang dipertimbangkan tiap pemisahan node ($\sqrt{16} = 4$) |
| `min_samples_leaf` | `4` | Minimal 4 sampel pada setiap *leaf node* sebagai regularisasi |
| `class_weight` | `"balanced"` | Penyeimbangan bobot kelas secara otomatis |
| `random_state` | `42` | *Seed* acak tetap agar hasil pelatihan dapat direproduksi ulang |

## 6.3 Skema Validasi Silang Berkelompok (`StratifiedGroupKFold`)

Agar estimasi performa mencerminkan kemampuan generalisasi ke perekam baru, validasi menggunakan **5-fold `StratifiedGroupKFold`** *out-of-fold* (`n_splits=5`, `shuffle=True`, `random_state=42`) dengan **`groups=source_student_id`** (35 kelompok sumber perekam).

Pada setiap fold, seluruh sampel dari mahasiswa yang sama hanya berada di subset latih **atau** subset uji, sehingga **`group_overlap = 0`** di seluruh fold. Rincian pembagian data tiap fold (dari `reports/grouped_cv_folds.csv`) adalah:

| Fold | Baris Latih (*Train*) | Baris Uji (*Test*) | Grup Latih | Grup Uji | Overlap Grup |
|---:|---:|---:|---:|---:|---:|
| Fold 1 | 142 | 34 | 28 | 7 | 0 |
| Fold 2 | 139 | 37 | 27 | 8 | 0 |
| Fold 3 | 143 | 33 | 29 | 6 | 0 |
| Fold 4 | 139 | 37 | 28 | 7 | 0 |
| Fold 5 | 141 | 35 | 28 | 7 | 0 |

## 6.4 Pelatihan Model Final dan Ekspor Artefak

Setelah seluruh prediksi *out-of-fold* dikumpulkan untuk evaluasi objektif, model final `RandomForestClassifier` dengan parameter yang sama dilatih ulang (*refit*) menggunakan keseluruhan **176 sampel bersih** (`final_model.fit(X, y)`), lalu diekspor menggunakan `joblib.dump`:

- **`models/random_forest.joblib`**: Berisi objek model terlatih (`model`) dan daftar urutan 16 fitur (`feature_names`).
- **`models/model_metadata.json`**: Menyimpan parameter model, daftar fitur, konfigurasi *sample rate* 22.050 Hz, serta ringkasan evaluasi 5-fold OOF.
- **`reports/`**: Menyimpan `evaluation_results.json`, `grouped_cv_folds.csv`, `oof_predictions.csv`, dan `feature_importance.csv`.
