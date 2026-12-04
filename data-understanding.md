# Data Understanding — Deskripsi Dataset dan Eksplorasi Awal

Tahap *Data Understanding* berfokus pada pengenalan dataset awal, struktur tabel fitur, distribusi kelas, serta audit integritas menggunakan *fingerprint* SHA-256.

## 2.1 Asal dan Struktur Dataset Awal

Dataset proyek bersumber dari kontribusi mahasiswa kelas Penambangan Sains Data (PSD-A) yang terdiri atas dua arsip audio MP3 (`berisik` dan `non_berisik`) beserta berkas fitur hasil ekstraksi `data/dataset_fitur_suara_original.csv`.

Audit awal pada `data/dataset_manifest.csv` dan `data/dataset_audit_summary.json` menunjukkan rincian sebagai berikut:

| Kelas Target | Kode Label CSV | Jumlah Entri Awal | Persentase |
|---|---|---:|---:|
| Berisik (`berisik`) | `1` | 100 | 50,00% |
| Non-berisik (`non_berisik`) | `0` | 100 | 50,00% |
| **Total** | | **200** | **100,00%** |

Pemeriksaan konsistensi antara CSV fitur dan arsip MP3 memastikan:
- Seluruh **200 nama file** pada `data/dataset_fitur_suara_original.csv` cocok dengan 200 berkas audio di dalam dua arsip ZIP.
- Tabel awal memiliki dimensi **200 baris × 18 kolom** (`nama_file`, 16 fitur numerik kontinu, dan `label`).
- Tidak ditemukan nilai kosong (*missing cells* = **0**) maupun baris CSV yang terduplikasi persis secara teks (*duplicate rows* = **0**).
- Teridentifikasi sebanyak **35 ID sumber mahasiswa** (`student_id`) unik dari pola penamaan berkas.

```{figure} images/raw_class_distribution.png
---
name: fig-raw-class-dist
width: 75%
align: center
---
Distribusi kelas pada dataset awal (200 berkas MP3: 100 Berisik dan 100 Non-berisik).
```

## 2.2 Audit Duplikasi dan Konflik Label (SHA-256)

Meskipun nama file pada CSV berbeda-beda, pemeriksaan integritas isi biner menggunakan *hash fingerprinting* **SHA-256** (`data/duplicate_audit.csv`) mengungkap adanya berkas audio dengan isi identik:

- Dari **200 entri awal**, terdapat **177 nilai hash SHA-256 unik**.
- Terdeteksi **18 kelompok konten byte-identik**, yang terbagi menjadi:
  1. **17 kelompok duplikasi intra-kelas (*duplicate_same_label*)**: Melibatkan **39 entri** yang memiliki isi biner sama persis di dalam kelas label yang sama (sehingga terdapat **22 salinan berlebih** — 11 pada kelas `berisik` dan 11 pada kelas `non_berisik`).
  2. **1 kelompok konflik lintas-kelas (*conflicting_label*)**: Satu nilai hash SHA-256 (`c963e6beecaa3b2cff4db82b8f86aafa4e50ab33ea7065e1bf73ee954a63830e`) muncul pada dua berkas dengan label yang bertentangan:
     - `24-034 berisik 1.mp3` (label `berisik`)
     - `24-034 non-berisik 1.mp3` (label `non_berisik`)

Karena kedua berkas konflik identik hingga tingkat biner, label sebenarnya tidak dapat dipastikan dari metadata saja sehingga kedua entri tersebut dikeluarkan sementara dari matriks pemodelan. Sementara untuk 17 kelompok duplikasi dalam kelas yang sama, dipertahankan satu perwakilan per hash agar model tidak bias terhadap konten yang berulang.

## 2.3 Distribusi Dataset Bersih Setelah Audit

Setelah pembersihan dijalankan oleh `prepare_dataset.py` menjadi `data/features_model.csv`, diperoleh **176 sampel unik yang seimbang sempurna**:

| Kelas Target | Jumlah Awal | Konflik Lintas-Kelas Dikeluarkan | Salinan Intra-Kelas Dihapus | Jumlah Bersih |
|---|---:|---:|---:|---:|
| Berisik (`berisik`) | 100 | 1 | 11 | **88** |
| Non-berisik (`non_berisik`) | 100 | 1 | 11 | **88** |
| **Total** | **200** | **2** | **22** | **176** |

```{figure} images/cleaned_class_distribution.png
---
name: fig-cleaned-class-dist
width: 75%
align: center
---
Distribusi kelas setelah tahap deduplikasi SHA-256 dan eksklusi konflik label (176 sampel bersih: 88 Berisik dan 88 Non-berisik).
```

## 2.4 Karakteristik Nilai Fitur Utama

Berdasarkan 176 sampel bersih pada `data/features_model.csv`, fitur energi `rms_mean` menunjukkan kecenderungan pemisahan yang jelas antara kelas `berisik` (rata-rata `0,0884`, median `0,0792`) dan kelas `non_berisik` (rata-rata `0,0316`, median `0,0196`), meskipun tetap terdapat area tumpang-tindih (*overlap*) yang membutuhkan dukungan fitur spektral dan MFCC lainnya.
