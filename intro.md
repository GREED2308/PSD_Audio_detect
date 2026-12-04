# Sistem Klasifikasi Audio Berisik dan Non-berisik

**PSD Audio Detect — Klasifikasi Suara Sekitar Menggunakan Ekstraksi Fitur Librosa dan Random Forest**

- **Mata Kuliah:** Penambangan Sains Data (PSD-A)
- **Kelompok:** Kelompok 1
  - `24-100` — Verdi Setyawan Ardiansyah Putra
  - `24-125` — Triswanti Jannatul Ma'wa
  - `24-137` — Deo Candra Saputra
  - `24-123` — Alghifari Amar Mukhasyafah
- **Repositori:** [github.com/GREED2308/PSD_Audio_detect](https://github.com/GREED2308/PSD_Audio_detect)
- **Dataset:** 200 rekaman MP3 (100 berisik dan 100 non-berisik) kelas PSD-A
- **Metodologi:** CRISP-DM (*Cross-Industry Standard Process for Data Mining*) {cite}`chapman2000crisp`

---

## Ringkasan Proyek

Proyek **PSD Audio Detect** membangun pipeline klasifikasi audio dua kelas (`berisik` dan `non_berisik`) dari tahap *Business Understanding* hingga *Deployment* menggunakan metodologi CRISP-DM. Audio diproses menjadi **mono** dengan *sample rate* **22.050 Hz**, lalu direpresentasikan oleh **16 fitur statistik rata-rata (*mean*)** menggunakan Librosa {cite}`librosa2020`, yaitu `rms_mean`, `centroid_mean`, `zcr_mean`, serta `mfcc_1_mean` hingga `mfcc_13_mean`.

Dataset awal berisi **200 entri** (100 berisik dan 100 non-berisik) pada `data/dataset_fitur_suara_original.csv`. Audit integritas berbasis *hash* SHA-256 (`prepare_dataset.py`) menemukan **18 kelompok konten identik** (17 kelompok duplikasi intra-kelas dan 1 konflik lintas-kelas pada `24-034`). Setelah 22 salinan berlebih dalam kelas yang sama dihapus dan 2 entri konflik lintas-kelas dikeluarkan sementara, diperoleh **176 sampel bersih yang seimbang**: **88 berisik** dan **88 non-berisik** dari **35 kelompok sumber perekam** (`source_student_id`).

Model **`RandomForestClassifier`** {cite}`scikitlearn` (`n_estimators=200`, `min_samples_leaf=4`, `max_features='sqrt'`, `class_weight='balanced'`, `random_state=42`) dievaluasi menggunakan skema **5-fold `StratifiedGroupKFold`** *out-of-fold* berdasarkan `source_student_id` (0 tumpang-tindih kelompok antara data latih dan uji). Evaluasi menghasilkan **Accuracy 75,57%**, **Balanced Accuracy 75,57%**, **Macro Precision 75,57%**, **Macro Recall 75,57%**, dan **Macro F1-score 75,57%**. Model final kemudian dilatih ulang pada seluruh 176 sampel bersih, disimpan ke `models/random_forest.joblib`, dan diintegrasikan ke aplikasi web **Streamlit + WebRTC** {cite}`streamlitwebrtc` yang dikemas dengan **Docker Compose** (port `8001:8080`) untuk deteksi suara mikrofon secara langsung.

---

## Daftar Isi

1. [Business Understanding — Latar Belakang, Tujuan, dan Rumusan Masalah](business-understanding.md)
2. [Data Understanding — Deskripsi Dataset dan Eksplorasi Awal](data-understanding.md)
3. [Crawling Data — Proses Pengumpulan Data Audio](crawling.md)
4. [Preprocessing — Pembersihan dan Persiapan Data](preprocessing.md)
5. [Feature Extraction — Ekstraksi Fitur dari Sinyal Audio](feature-extraction.md)
6. [Modeling — Pembangunan Model Klasifikasi](modeling.md)
7. [Evaluation — Evaluasi Performa Model](evaluation.md)
8. [Deployment — Sistem Inferensi Aplikasi Web Streamlit](deployment.md)
9. [Conclusion — Kesimpulan dan Saran Pengembangan Lanjutan](conclusion.md)
