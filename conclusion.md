# Conclusion — Kesimpulan dan Saran Pengembangan Lanjutan

Bab penutup ini merangkum hasil utama proyek **PSD Audio Detect** serta rekomendasi pengembangan lanjutan.

## 9.1 Kesimpulan Proyek

1. **Pipeline Sains Data Terpadu (CRISP-DM)**: Proyek berhasil membangun alur kerja klasifikasi suara lingkungan (`berisik` vs `non_berisik`) mulai dari audit data, pembersihan dataset (`prepare_dataset.py`), ekstraksi fitur (`src/audio_features.py`), pemodelan & evaluasi (`train_model.py`), hingga deployment aplikasi web (`app.py`) dalam Docker Compose.
2. **Audit dan Pembersihan Dataset**: Dari 200 rekaman MP3 awal (100 berisik dan 100 non-berisik), audit SHA-256 mengidentifikasi 18 kelompok duplikasi (17 intra-kelas dan 1 konflik lintas-kelas `24-034`). Setelah 22 salinan berlebih dihapus dan 2 entri konflik dikeluarkan sementara, diperoleh **176 sampel bersih yang seimbang** (88 berisik dan 88 non-berisik) dari **35 kelompok sumber**.
3. **Ekstraksi 16 Fitur Akustik Konsisten**: Pipeline menstandarkan audio ke **mono 22.050 Hz** dan mengekstrak **16 fitur *mean*** (`rms_mean`, `centroid_mean`, `zcr_mean`, dan `mfcc_1_mean`–`mfcc_13_mean`) secara identik antara pelatihan CSV dan mikrofon langsung.
4. **Validasi Bebas Kebocoran Data**: Skema **5-fold `StratifiedGroupKFold`** berbasis `source_student_id` memastikan **`group_overlap = 0`** antara data latih dan data uji.
5. **Performa Model Random Forest**: Model `RandomForestClassifier` (200 pohon keputusan, `min_samples_leaf=4`, `max_features='sqrt'`, `class_weight='balanced'`) mencapai **Accuracy 75,57%**, **Balanced Accuracy 75,57%**, dan **Macro F1-score 75,57%** pada evaluasi *out-of-fold* 176 sampel (133 prediksi benar, 43 salah).
6. **Aplikasi Interaktif & Docker**: Model terintegrasi ke antarmuka Streamlit + WebRTC lengkap dengan visualizer waveform/equalizer HTML Canvas, suara peringatan `assets/jangan_berisik.mp3`, serta konfigurasi Docker Compose pada port **`8001:8080`**.

## 9.2 Saran Pengembangan Lanjutan

1. **Verifikasi Manual Label Sumber**: Melakukan pengecekan dengar manual terhadap seluruh sampel dataset, khususnya untuk menyelesaikan konflik label pada `24-034` dan meninjau sampel yang sering salah diprediksi di `reports/oof_predictions.csv`.
2. **Penambahan Data & Variasi Lingkungan**: Memperbanyak rekaman independen dari beragam jenis mikrofon, jarak sumber suara, serta skenario ruangan baru.
3. **Eksplorasi Fitur Tambahan & Model Spektrogram**: Menambahkan fitur variasi temporal (*standard deviation* / delta MFCC) atau mencoba pendekatan *deep learning* berbasis spektrogram Mel (seperti CNN atau Audio Spectrogram Transformer).
4. **Kalibrasi Skor & Hosting HTTPS**: Menerapkan kalibrasi probabilitas serta melakukan *deployment* ke server ber-HTTPS dengan konfigurasi TURN agar deteksi mikrofon langsung dapat diakses dari perangkat jarak jauh.

---

## 9.3 Daftar Pustaka

```{bibliography}
```
