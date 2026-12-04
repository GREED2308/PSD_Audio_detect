# Deployment — Sistem Inferensi Aplikasi Web Streamlit & Docker

Tahap *Deployment* mengintegrasikan model terlatih (`models/random_forest.joblib`) ke dalam aplikasi web interaktif **Streamlit + WebRTC** (`app.py`) dan mengemasnya ke dalam container **Docker** untuk dijalankan secara konsisten.

## 8.1 Arsitektur Aplikasi Web Streamlit dan WebRTC

Alur kerja sistem inferensi langsung pada `app.py`:

1. **Penangkapan Audio Mikrofon (`streamlit-webrtc`)**: Pengguna menekan tombol **START** pada peramban dan memberikan izin mikrofon. Audio dikirim melalui koneksi WebRTC (`WebRtcMode.SENDONLY`) dengan *audio constraints* `echoCancellation=False`, `noiseSuppression=False`, dan `autoGainControl=False` agar karakteristik suara lingkungan tetap asli.
2. **Resampling & Rolling Window**: Frame audio yang diterima di-*resample* menggunakan `av.AudioResampler(format="s16", layout="mono", rate=22050)` menjadi mono **22.050 Hz**, lalu ditampung ke dalam *rolling buffer* (`rolling_audio`).
3. **Ekstraksi 16 Fitur & Klasifikasi Berkala**: Setelah jendela audio penuh (default 10 detik), setiap interval pembaruan (default 2 detik) fungsi `extract_feature_vector(rolling_audio, SAMPLE_RATE)` dari `src/audio_features.py` menghitung 16 fitur *mean*, kemudian model Random Forest memprediksi kelas (`Berisik` atau `Non-berisik`) serta skor probabilitasnya (`predict_proba`).
4. **Privasi Audio (*In-Memory*)**: Aplikasi memproses audio sepenuhnya di memori kerja dan **tidak menyimpan rekaman audio ke disk secara permanen**.

```python
# app.py (Kutipan inisialisasi model dan inferensi rolling window)
from src.audio_features import FEATURE_NAMES, SAMPLE_RATE, extract_feature_vector
from src.wave_visualizer import render_waveform

@st.cache_resource
def load_model_payload():
    return joblib.load(MODEL_PATH)

payload = load_model_payload()
model = payload["model"]
features_order = payload.get("feature_names", FEATURE_NAMES)

# Di dalam loop pemrosesan WebRTC:
feature_vector = extract_feature_vector(rolling_audio, SAMPLE_RATE)
frame = pd.DataFrame([feature_vector], columns=features_order)
prediction = str(model.predict(frame)[0])
scores_arr = model.predict_proba(frame)[0]
```

## 8.2 Fitur Antarmuka dan Pengaturan Sidebar

Pada bilah sisi (*sidebar*) aplikasi `app.py`, pengguna dapat mengatur:
- **Panjang jendela audio (`window_seconds`)**: 5–15 detik (default **10 detik**).
- **Interval pembaruan prediksi (`update_seconds`)**: 1–5 detik (default **2 detik**).
- **Suara peringatan otomatis (`play_voice_alert`)**: Memutar berkas `assets/jangan_berisik.mp3` ketika hasil prediksi berubah menuju kelas `Berisik`, lengkap dengan tombol **"Tes suara peringatan"**.
- **Ambang hening visualisasi (`visual_threshold`)**: Rentang 0,001–0,030 (default **0,008**) untuk mengatur sensitivitas tampilan garis datar pada visualizer.

## 8.3 Visualizer Gelombang Suara (*Waveform & Equalizer*)

Modul `src/wave_visualizer.py` merender komponen HTML Canvas interaktif yang diperbarui setiap ~0,30 detik:
- Jika RMS dari 300 ms audio terbaru berada di bawah `visual_threshold`, grafik ditampilkan sebagai **garis lurus datar** (`HENING / DI BAWAH AMBANG`).
- Jika suara melampaui ambang, canvas menggambar **gelombang waveform** (~0,28 detik terakhir) dan **batang equalizer** berbasis selubung RMS (~1,8 detik terakhir).
- Ambang visualisasi hanya memengaruhi tampilan grafik dan tidak mengubah input fitur menuju model.

```{figure} images/live_visualizer_preview_comparison.png
---
name: fig-live-visualizer
width: 90%
align: center
---
Pratinjau visualizer HTML Canvas pada kondisi hening (atas) dan sinyal uji aktif (bawah).
```

## 8.4 Cara Menjalankan Aplikasi

### A. Menjalankan Secara Lokal dengan Python

```bash
git clone https://github.com/GREED2308/PSD_Audio_detect.git
cd PSD_Audio_detect

# Buat dan aktifkan virtual environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Buka `http://localhost:8501` di browser, izinkan mikrofon, lalu tekan **START**.

### B. Menjalankan dengan Docker Compose (Kelompok 1)

Proyek menyediakan `Dockerfile` (berbasis `python:3.13-slim` dengan `ffmpeg`, `libsndfile1`, dan user non-root `appuser`) serta `docker-compose.yml` dengan pemetaan port **`8001:8080`** khusus Kelompok 1:

```bash
docker compose config
docker compose up --build -d
```

Buka aplikasi di browser pada **`http://localhost:8001`**. Untuk menghentikan container:

```bash
docker compose down
```

## 8.5 Catatan Teknis & Troubleshooting

- **HTTPS untuk Akses Remote**: Browser mengizinkan akses mikrofon pada `localhost`. Apabila aplikasi dijalankan di server/IP publik, koneksi **HTTPS** wajib digunakan agar browser mengizinkan akses mikrofon.
- **Jaringan WebRTC**: Jaringan kampus atau firewall ketat mungkin membutuhkan konfigurasi server STUN/TURN tambahan.
- **Autoplay Audio Peringatan**: Beberapa browser membatasi pemutaran audio otomatis; pengguna dapat memanfaatkan tombol **"Tes suara peringatan"** atau kontrol pemutar audio yang tampil.

```{important}
**Catatan Sifat Situs Web Statis**:
Situs dokumentasi Jupyter Book ini adalah web statis (HTML/CSS/JS) yang di-host di GitHub Pages untuk menyajikan laporan teknis proyek secara utuh. Aplikasi deteksi mikrofon `app.py` membutuhkan proses Python, PyAV, dan WebRTC aktif sehingga dijalankan secara lokal (`streamlit run app.py`) atau melalui container Docker (`docker compose up --build -d`), bukan langsung di dalam halaman statis GitHub Pages.
```
