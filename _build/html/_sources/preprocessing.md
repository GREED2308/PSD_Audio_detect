# Preprocessing — Pembersihan dan Persiapan Data

Tahap *Preprocessing / Data Preparation* memastikan bahwa dataset tabular maupun sinyal audio langsung (*live*) berada dalam kondisi bersih, seragam, bebas duplikasi, dan terlindungi dari kebocoran data (*data leakage*).

## 4.1 Pembersihan Dataset Tabular (`prepare_dataset.py`)

Proses pembersihan dataset diotomasi melalui skrip `prepare_dataset.py` yang menggabungkan `data/dataset_fitur_suara_original.csv` dan `data/dataset_manifest.csv`:

1. **Validasi Kelengkapan Data**: Memeriksa tidak adanya nama file ganda pada CSV fitur, memastikan seluruh baris memiliki pasangan hash SHA-256 di manifest, dan memastikan tidak ada nilai kosong (`NaN`) pada 16 kolom fitur.
2. **Eksklusi Konflik Lintas-Kelas**: Mendeteksi hash SHA-256 yang muncul pada lebih dari satu `class_folder`, lalu mengeluarkan seluruh baris berkonflik tersebut (`24-034 berisik 1.mp3` dan `24-034 non-berisik 1.mp3`).
3. **Deduplikasi Intra-Kelas**: Menghapus salinan berlebih untuk konten identik dalam kelas yang sama (`drop_duplicates(subset="sha256", keep="first")`), mengurangi 22 baris redundan.
4. **Pemetaan Label & Identitas Sumber**: Mengonversi label `0` menjadi `"non_berisik"` dan `1` menjadi `"berisik"`, serta menyertakan kolom `source_student_id` sebagai identitas kelompok sumber.
5. **Penyimpanan Dataset Bersih**: Menghasilkan `data/features_model.csv` berisi tepat **176 baris** (88 `non_berisik` dan 88 `berisik`).

## 4.2 Arsitektur Decoding dan Standardisasi Sinyal Audio (`src/audio_features.py`)

Untuk pemrosesan berkas audio fisik maupun aliran audio langsung dari mikrofon WebRTC, modul `src/audio_features.py` menerapkan aturan standardisasi berikut:

1. **Decoding Berlapis (Librosa + FFmpeg Fallback)**:
   - Jalur utama membaca audio menggunakan `librosa.load(path, sr=22050, mono=True)` {cite}`librosa2020`.
   - Jika dekoder utama gagal membaca kontainer berkas tertentu, fungsi `load_audio()` otomatis menjalankan `ffmpeg` melalui `subprocess` untuk mengonversi audio menjadi aliran PCM 16-bit mono 22.050 Hz melalui `pipe:1`, kemudian membacanya dengan `soundfile`.
2. **Konversi Saluran Tunggal (Mono)**: Audio multi-kanal (stereo) diubah menjadi mono agar konsisten di semua input.
3. **Resampling Seragam ke 22.050 Hz (`SAMPLE_RATE = 22_050`)**: Nilai fitur pada `dataset_fitur_suara_original.csv` telah diverifikasi kecocokannya dengan *sample rate* default Librosa sebesar **22.050 Hz**. Oleh karena itu, baik pembacaan file maupun audio mikrofon live di-*resample* ke **22.050 Hz** agar distribusi fitur tetap selaras.
4. **Tanpa Normalisasi Amplitudo & Retensi Keheningan**: Sistem sengaja tidak melakukan normalisasi volume puncak (*peak normalization*) maupun pembuangan bagian hening (*silence trimming*), karena tingkat energi absolut dan jeda senyap merupakan ciri pembeda utama antara suara berisik dan non-berisik.
5. **Validasi Numerik**: Memastikan sinyal tidak kosong dan seluruh sampel bernilai terhingga (`np.isfinite`).

## 4.3 Pencegahan Kebocoran Data (*Data Leakage*)

Rekaman dari satu mahasiswa atau perangkat perekam yang sama cenderung memiliki karakteristik akustik ruangan dan mikrofon yang mirip. Apabila rekaman dari `source_student_id` yang sama tersebar ke data latih dan data uji secara bersamaan, akurasi model akan menjadi terlalu optimistis (*overoptimistic*) karena model mengenali karakter mikrofon, bukan pola kebisingan.

Oleh sebab itu, pada tahap pelatihan (`train_model.py`), pemisahan validasi silang menggunakan **`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`** {cite}`scikitlearn` dengan parameter `groups=df["source_student_id"]`. Hasil validasi memverifikasi bahwa nilai **`group_overlap = 0`** di seluruh 5 fold dari **35 kelompok sumber**.
