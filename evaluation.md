# Evaluation — Evaluasi Performa Model

Tahap *Evaluation* mengukur performa model Random Forest menggunakan prediksi **out-of-fold (OOF)** dari **5-fold `StratifiedGroupKFold`** (`groups=source_student_id`). Dengan skema ini, seluruh **176 sampel bersih** mendapatkan prediksi dari model yang belum pernah melihat data dari kelompok sumber sampel tersebut.

## 7.1 Ringkasan Metrik Evaluasi Keseluruhan (OOF)

Berdasarkan `reports/evaluation_results.json` dan `TEST_RESULTS.txt`, hasil evaluasi *out-of-fold* secara keseluruhan adalah:

| Metrik Evaluasi | Nilai |
|---|---:|
| **Accuracy** | **75,57%** (0,7557) |
| **Balanced Accuracy** | **75,57%** (0,7557) |
| **Macro Precision** | **75,57%** (0,7557) |
| **Macro Recall** | **75,57%** (0,7557) |
| **Macro F1-score** | **75,57%** (0,7557) |

Dari 176 sampel yang dievaluasi (`reports/oof_predictions.csv`), sebanyak **133 sampel** terklasifikasi benar dan **43 sampel** mengalami kesalahan prediksi.

## 7.2 Performa per Fold

Performa model pada masing-masing dari 5 fold (`reports/grouped_cv_folds.csv`) menunjukkan variasi antar-kelompok sumber:

| Fold | Data Latih | Data Uji | Accuracy | Macro F1-score |
|---:|---:|---:|---:|---:|
| Fold 1 | 142 | 34 | 70,59% | 70,18% |
| Fold 2 | 139 | 37 | 72,97% | 71,27% |
| Fold 3 | 143 | 33 | 72,73% | 71,79% |
| Fold 4 | 139 | 37 | **89,19%** | **89,18%** |
| Fold 5 | 141 | 35 | 71,43% | 71,41% |

```{figure} images/fold_accuracy.png
---
name: fig-fold-accuracy
width: 75%
align: center
---
Perbandingan nilai akurasi pada masing-masing fold validasi 5-fold `StratifiedGroupKFold`.
```

## 7.3 Laporan Klasifikasi per Kelas (*Classification Report*)

Rincian performa untuk masing-masing kelas target dari prediksi *out-of-fold*:

| Kelas Target | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| **Non-berisik** (`non_berisik`) | 75,28% | 76,14% | 75,71% | 88 |
| **Berisik** (`berisik`) | 75,86% | 75,00% | 75,43% | 88 |
| **Macro Average** | **75,57%** | **75,57%** | **75,57%** | **176** |
| **Weighted Average** | **75,57%** | **75,57%** | **75,57%** | **176** |

Kedua kelas menunjukkan keseimbangan metrik yang merata pada kisaran ~75–76%.

## 7.4 Matriks Konfusi (*Confusion Matrix*)

Matriks konfusi OOF (urutan label: `non_berisik`, `berisik`):

| Label Aktual \ Prediksi Model | Prediksi Non-berisik | Prediksi Berisik | Total Aktual |
|---|---:|---:|---:|
| **Aktual Non-berisik** | **67** (*True Negative*) | **21** (*False Positive*) | 88 |
| **Aktual Berisik** | **22** (*False Negative*) | **66** (*True Positive*) | 88 |
| **Total Prediksi** | 89 | 87 | **176** |

```{figure} images/confusion_matrix.png
---
name: fig-confusion-matrix
width: 75%
align: center
---
Confusion Matrix 5-fold StratifiedGroupKFold Out-of-Fold (67 TN, 21 FP, 22 FN, 66 TP).
```

## 7.5 Tingkat Kepentingan Fitur (*Feature Importance*)

Berdasarkan `reports/feature_importance.csv` dari model final Random Forest, berikut adalah 10 fitur dengan kontribusi terbesar (*mean decrease in impurity*):

| Peringkat | Nama Fitur | Nilai Importance |
|---:|---|---:|
| 1 | `rms_mean` | `0,2022` |
| 2 | `mfcc_1_mean` | `0,1765` |
| 3 | `mfcc_5_mean` | `0,0905` |
| 4 | `mfcc_3_mean` | `0,0819` |
| 5 | `mfcc_6_mean` | `0,0545` |
| 6 | `mfcc_7_mean` | `0,0499` |
| 7 | `zcr_mean` | `0,0455` |
| 8 | `centroid_mean` | `0,0434` |
| 9 | `mfcc_9_mean` | `0,0414` |
| 10 | `mfcc_11_mean` | `0,0365` |

```{figure} images/feature_importance.png
---
name: fig-feature-importance
width: 85%
align: center
---
Sepuluh fitur dengan nilai *Feature Importance* tertinggi pada model Random Forest.
```

## 7.6 Keterbatasan Evaluasi

1. **Label Belum Diverifikasi Manual Seluruhnya**: Evaluasi mengukur kesesuaian prediksi model terhadap label folder sumber yang diberikan kelas, bukan *ground-truth* semantik yang telah diaudit satu per satu secara manual.
2. **Satu Konflik Lintas-Kelas Dikeluarkan**: Dua berkas identik milik `24-034` yang memiliki label berlawanan dikeluarkan sementara sampai label aslinya terkonfirmasi.
3. **Perbedaan Durasi Training vs Live**: Audio pelatihan berdurasi panjang (~30 detik), sedangkan inferensi mikrofon langsung menggunakan jendela bergulir yang lebih pendek (default 10 detik) dan bergantung pada kualitas perangkat mikrofon serta akustik ruangan.
