# Data
Dataset: **Indonesian News Title Dataset (detik.com)** — Ibrahim, I. https://github.com/ibamibrahim/dataset-judul-berita-indonesia
Berkas CSV (`detik_news_title.csv`) dimuat langsung dari URL raw GitHub oleh notebook dan `src/data_preprocessing.py`, sehingga `raw/` dan `processed/` sengaja kosong (di-ignore Git).
- 91.017 baris mentah; 90.891 setelah membuang 126 judul duplikat.
- Kolom: `date`, `url`, `title`, `category`. Kolom `url` tidak dipakai (memuat nama kategori sehingga membocorkan label).
- Periode 1 Januari – 13 Juni 2020; 9 kategori; rasio kelas terbesar : terkecil = 13,3 : 1.
