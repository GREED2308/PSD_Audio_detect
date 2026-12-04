# Business Understanding — Latar Belakang, Tujuan, dan Rumusan Masalah

Tahap pertama dari metodologi CRISP-DM (*Cross-Industry Standard Process for Data Mining*) {cite}`chapman2000crisp` adalah *Business Understanding*, yang bertujuan memahami kebutuhan proyek dari sisi pemecahan masalah praktis dan menerjemahkannya ke dalam definisi masalah sains data yang terukur.

## 1.1 Latar Belakang

Audio lingkungan memiliki karakteristik yang sangat beragam ditinjau dari energi sinyal, distribusi spektrum frekuensi, serta dinamika akustiknya. Pada berbagai ruang aktivitas seperti ruang belajar, ruang kerja, perpustakaan, maupun area publik, keberadaan suara berisik dapat mengganggu konsentrasi dan kenyamanan. Pemeriksaan secara manual terhadap banyak rekaman audio memakan waktu dan tenaga yang besar. Oleh karena itu, proyek ini membangun sistem klasifikasi otomatis untuk memprediksi apakah suatu sinyal audio lingkungan tergolong ke dalam kategori **Berisik** atau **Non-berisik** berdasarkan fitur akustik.

## 1.2 Rumusan Masalah

Berdasarkan latar belakang tersebut, rumusan masalah utama dalam proyek ini adalah:
> Bagaimana merancang dan membangun sistem klasifikasi audio dua kelas (`berisik` dan `non_berisik`) secara otomatis menggunakan ekstraksi 16 fitur akustik Librosa dan algoritma Random Forest, serta menyajikannya dalam aplikasi web deteksi mikrofon langsung yang dikemas dengan Docker?

## 1.3 Tujuan Proyek

Tujuan spesifik proyek ini mencakup:
1. **Memahami dan mengaudit kualitas dataset audio**: Memeriksa kelengkapan fitur pada dataset kelas PSD-A (200 entri) serta mendeteksi duplikasi dan konflik label menggunakan *hash* SHA-256.
2. **Menyiapkan pipeline pra-pemrosesan yang konsisten**: Menyusun prosedur decoding audio (Librosa dengan *fallback* FFmpeg), konversi **mono**, dan *resampling* seragam pada **22.050 Hz** melalui `src/audio_features.py`.
3. **Mengekstrak 16 fitur akustik berdimensi tetap**: Menghasilkan vektor 16 fitur rata-rata (*mean*) yang terdiri atas `rms_mean`, `centroid_mean`, `zcr_mean`, dan `mfcc_1_mean` sampai `mfcc_13_mean`.
4. **Melatih dan mengevaluasi model bebas kebocoran data**: Membangun model `RandomForestClassifier` dengan validasi **5-fold `StratifiedGroupKFold`** berbasis `source_student_id` agar tidak terjadi kebocoran data (*data leakage*) antar-perekam.
5. **Menyediakan aplikasi inferensi langsung berbasis web dan Docker**: Mengintegrasikan model terlatih ke aplikasi Streamlit + `streamlit-webrtc` (`app.py`) lengkap dengan visualizer gelombang suara dan suara peringatan otomatis, serta mengemasnya dalam `Dockerfile` dan `docker-compose.yml` pada port `8001:8080`.

## 1.4 Pengguna dan Ruang Lingkup

- **Sasaran Pengguna**: Mahasiswa, dosen penilai, dan penguji proyek mata kuliah Penambangan Sains Data (PSD-A) yang ingin menguji deteksi suara sekitar secara langsung melalui peramban.
- **Ruang Lingkup Input**: Aliran audio mikrofon peramban melalui koneksi WebRTC tanpa perlu mengunggah berkas audio, dianalisis dalam jendela bergulir (*rolling window*) dengan panjang default **10 detik** (dapat diatur 5–15 detik) dan pembaruan prediksi default setiap **2 detik** (dapat diatur 1–5 detik).
- **Ruang Lingkup Output**: Prediksi kelas (`Berisik` atau `Non-berisik`), skor model per kelas (`predict_proba`), nilai RMS jendela terkini, visualisasi waveform/equalizer HTML Canvas, serta audio peringatan `"Jangan berisik!"` (`assets/jangan_berisik.mp3`) saat status berubah menjadi `Berisik`.
- **Batasan Sistem**: Proyek ini merupakan prototipe akademik, **bukan** alat ukur intensitas kebisingan terkalibrasi dalam satuan desibel (dB).

## 1.5 Definisi Target dan Kriteria Keberhasilan

- **Definisi Target**: Label kelas target bersifat biner, yaitu `non_berisik` (`0`) dan `berisik` (`1`), mengikuti label dataset sumber perkuliahan.
- **Kriteria Keberhasilan Teknis**:
  1. Pipeline pembersihan data (`prepare_dataset.py`), pelatihan model (`train_model.py`), dan ekstraksi fitur (`src/audio_features.py`) berjalan end-to-end tanpa galat serta konsisten antara proses latih dan inferensi live (16 fitur *mean*, mono 22.050 Hz).
  2. Validasi silang 5-fold `StratifiedGroupKFold` memiliki nilai tumpang-tindih kelompok sumber (`group_overlap`) tepat **0** pada seluruh fold.
  3. Model dievaluasi secara menyeluruh menggunakan metrik *Accuracy*, *Balanced Accuracy*, *Macro Precision*, *Macro Recall*, *Macro F1-score*, dan *Confusion Matrix*.
  4. Aplikasi web Streamlit mampu menangkap audio mikrofon browser secara *in-memory* (tanpa menyimpan rekaman ke disk) dan berjalan dalam container Docker Compose pada port `8001:8080`.
