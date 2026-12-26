# Instruksi menjalankan eksperimen
## Opsi A — Google Colab (disarankan)
1. Unggah `notebooks/Project_Berita_Lengkap_M1-M7.ipynb` ke Colab.
2. Runtime → Run all (±45–60 menit; sel tuning M6 paling lama). Dataset dimuat otomatis dari URL GitHub.
3. Hasil tersimpan di folder `hasil_lanjutan/` (tabel, gambar, model, REKAP_EKSPERIMEN.csv).
## Opsi B — lokal
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/train_final.py          # melatih model final dan mengevaluasi sekali pada data uji (±1 menit)
```
Keluaran: `models/final_model/model_final.joblib` dan `results/evaluation/hasil_uji_train_final.json`.
Hasil yang diharapkan: macro-F1 data uji ≈ 0,8559 (akurasi ≈ 0,8821), dengan versi library pada `environment.txt`.
## Memakai model tersimpan
```python
import joblib, pandas as pd
m = joblib.load("models/final_model/model_final.joblib")
# input: DataFrame dengan kolom teks_bersih, jumlah_kata, jumlah_kata_allcaps (lihat src/feature_engineering.py)
```
