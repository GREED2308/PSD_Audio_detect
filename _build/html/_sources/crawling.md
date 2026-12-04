# Crawling Data — Proses Pengumpulan Data Audio

Bab ini mendokumentasikan prosedur pengumpulan data (*data acquisition*) yang menjadi dasar empiris dalam proyek **PSD Audio Detect**.

## 3.1 Sumber dan Mekanisme Pengumpulan Data

Data audio dalam proyek ini dihimpun secara kolaboratif melalui kontribusi mahasiswa peserta mata kuliah **Penambangan Sains Data (PSD-A)**, bukan melalui *web scraping* otomatis:
- **Penyedia Dataset**: Kontributor mahasiswa kelas PSD-A sebanyak **35 ID sumber perekam** (`student_id`) yang teridentifikasi pada `data/dataset_manifest.csv`.
- **Kanal Distribusi**: Dua arsip audio MP3 terkompresi untuk kategori `berisik` (100 berkas) dan `non_berisik` (100 berkas) beserta tabel fitur `data/dataset_fitur_suara_original.csv` yang dibagikan untuk keperluan tugas proyek kelas.
- **Instrumen Perekaman**: Rekaman suara lingkungan diambil menggunakan perangkat mikrofon ponsel pintar atau laptop masing-masing kontributor dalam beragam kondisi sehari-hari.

## 3.2 Karakteristik Lingkungan Audio

Pengumpulan sampel audio mencakup dua kondisi akustik utama:

1. **Kategori Berisik (`berisik`)**:
   - Rekaman kondisi ruang dengan intensitas suara tinggi atau gangguan kebisingan nyata, seperti keramaian aktivitas manusia, lalu lintas kendaraan, dengung peralatan/kipas/AC, maupun suara latar dominan lainnya.
2. **Kategori Non-berisik (`non_berisik`)**:
   - Rekaman kondisi lingkungan yang relatif tenang atau minim interferensi kebisingan tinggi, seperti ruangan tertutup yang hening, suasana belajar mandiri, maupun latar belakang sunyi dengan amplitudo rendah.

## 3.3 Struktur Penamaan dan Pengelolaan Arsip

Berkas audio mentah ditempatkan secara lokal pada direktori `data/raw/` (tidak diunggah ke repositori GitHub melalui `.gitignore` guna menjaga ukuran repositori tetap ringan), sedangkan katalog audit dan fitur tersimpan di folder `data/`:

```text
data/
├── dataset_fitur_suara_original.csv   # 200 baris, 16 fitur numerik + label awal
├── dataset_manifest.csv               # Pemetaan nama file, class_folder, student_id, sha256
├── duplicate_audit.csv                # Daftar 18 kelompok duplikat & konflik SHA-256
├── dataset_audit_summary.json         # Ringkasan kuantitatif hasil audit dataset
└── features_model.csv                 # 176 sampel bersih siap latih (88 berisik, 88 non_berisik)
```

Format penamaan berkas pada umumnya menyertakan kode identitas mahasiswa di bagian awal nama file (misalnya `24-034`, `24-078`, `24-123`). Informasi `student_id` ini diekstrak ke dalam `dataset_manifest.csv` dan kolom `source_student_id` agar nantinya dapat dijadikan pengelompokan (*grouping*) saat validasi silang.

## 3.4 Audit Integritas Data Mentah

Sebelum pemodelan, seluruh 200 berkas diverifikasi melalui dua pemeriksaan:
1. **Pencocokan Berkas dengan Tabel CSV**: Memastikan seluruh 200 baris di `dataset_fitur_suara_original.csv` memiliki pasangan berkas MP3 yang valid di dalam arsip kelas.
2. **Pencatatan Fingerprint SHA-256**: Menghitung hash SHA-256 tiap berkas untuk mendeteksi duplikasi biner antar-berkas dan mencegah konflik label masuk ke pelatihan model.
