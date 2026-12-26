"""Latih model final, evaluasi sekali pada data uji, dan simpan artefak.
Jalankan dari akar repository:  python src/train_final.py
"""
import json, os, sys
import joblib
sys.path.insert(0, os.path.dirname(__file__))
from data_preprocessing import muat_data, bagi_data, SEED
from feature_engineering import tambah_fitur, buat_pipeline, FITUR_NUM_FINAL
from models import model_final
from evaluation import metrik_uji, bootstrap_ci

data = tambah_fitur(muat_data())
X_train, X_test, y_train, y_test = bagi_data(data)
cols = ["teks_bersih"] + FITUR_NUM_FINAL
D_train, D_test = data.loc[X_train.index, cols], data.loc[X_test.index, cols]

model = buat_pipeline(model_final()).fit(D_train, y_train)
pred = model.predict(D_test)
hasil = metrik_uji(y_test, pred); hasil["ci95_macro_f1"] = bootstrap_ci(y_test, pred)
print(json.dumps(hasil, indent=2))

os.makedirs("models/final_model", exist_ok=True); os.makedirs("results/evaluation", exist_ok=True)
joblib.dump(model, "models/final_model/model_final.joblib")
json.dump(hasil, open("results/evaluation/hasil_uji_train_final.json", "w"), indent=2)
