"""Fitur turunan dan pipeline representasi final (hasil M3, M4)."""
import re
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TEXT_COL = "title"
FITUR_NUM_FINAL = ["jumlah_kata", "jumlah_kata_allcaps"]


def hitung_kata_allcaps(judul) -> int:
    kata = re.findall(r"[A-Za-z]+", str(judul))
    return sum(1 for w in kata if len(w) >= 2 and w.isupper())


def tambah_fitur(data):
    """Tambahkan fitur numerik turunan ke DataFrame (in place) dan kembalikan."""
    data["jumlah_kata"] = data[TEXT_COL].str.split().str.len()
    data["jumlah_kata_allcaps"] = data[TEXT_COL].apply(hitung_kata_allcaps)
    data["tema_covid"] = data[TEXT_COL].str.contains(r"corona|covid|pandemi", case=False).astype(int)
    return data


def buat_pipeline(clf, ngram=(1, 2), min_df=2, sublinear=True, max_features=None, num=FITUR_NUM_FINAL):
    """TF-IDF + (opsional) fitur numerik ter-scale -> model. Semua di-fit hanya pada data latih."""
    trf = [("tfidf", TfidfVectorizer(ngram_range=ngram, min_df=min_df, sublinear_tf=sublinear,
                                     max_features=max_features), "teks_bersih")]
    if num:
        trf.append(("num", StandardScaler(), list(num)))
    return Pipeline([("ct", ColumnTransformer(trf)), ("clf", clf)])
