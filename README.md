# Klasifikasi Kategori Berita detik.com dari Judul (Project A13)
Proyek Machine Learning (classical ML): memprediksi 9 kategori berita detik.com hanya dari judulnya.
**Project ID:** A13 · **Kelompok:** Project Berita · **Anggota:** Matthew Rivandy (231111820), Oktapianus Zalukhu (231111267), Afni Titus Simanjuntak (231111841)

## Hasil utama
| | Macro-F1 (CV 5-fold) | Macro-F1 (data uji) | Akurasi (data uji) |
|---|---|---|---|
| Baseline: TF-IDF 5.000 + Logistic Regression balanced | 0,7542 | 0,7600 | 0,7965 |
| **Model final: TF-IDF 1–2 gram + 2 fitur numerik + LinearSVC (C=1,0)** | **0,8467** | **0,8559** (CI 95% 0,8494–0,8616) | **0,8821** |

Peningkatan terbesar berasal dari representasi teks (kosakata ±74 ribu fitur n-gram: +0,0486) dan pemilihan model margin-based linear; fitur turunan dan tuning memberi tambahan kecil tetapi konsisten. Seleksi fitur chi-square dan stopword removal tidak membantu.

## Struktur
`notebooks/` notebook lengkap M1–M7 · `src/` fungsi dan skrip latih final · `experiments/` tabel tiap eksperimen · `results/` gambar, tabel, evaluasi, analisis error · `models/` model final dan konfigurasi · `reports/` laporan per milestone dan laporan akhir · `reproducibility/` lingkungan, seed, instruksi.

## Menjalankan
```bash
pip install -r requirements.txt
python src/train_final.py
```
Atau jalankan notebook di Google Colab (lihat `reproducibility/run_instructions.md`).

## Data
Indonesian News Title Dataset (Ibrahim, I.): github.com/ibamibrahim/dataset-judul-berita-indonesia. Data tidak disimpan di repo; dimuat dari URL saat dijalankan (lihat `data/README.md`).

## Catatan
Keterbatasan utama: bag-of-words peka terhadap typo dan rentan terhadap pergeseran waktu (macro-F1 turun ±0,045 pada uji temporal); label kategori ambigu pada perbatasan news/finance/health. Detail di `reports/final_report/`.
