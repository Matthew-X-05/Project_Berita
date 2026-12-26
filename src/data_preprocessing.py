"""Pemuatan dan pembersihan data (identik dengan Milestone 1)."""
import re
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_URL = "https://raw.githubusercontent.com/ibamibrahim/dataset-judul-berita-indonesia/master/detik_news_title.csv"
TEXT_COL, LABEL_COL = "title", "category"
SEED = 42


def bersihkan(s: str) -> str:
    """Huruf kecil, hapus URL dan simbol, rapikan spasi."""
    s = s.lower()
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def muat_data(path_or_url: str = DATA_URL) -> pd.DataFrame:
    """Muat dataset, buang duplikat judul dan baris kosong, tambah kolom teks bersih."""
    df = pd.read_csv(path_or_url)
    df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str)
    data = df.drop_duplicates(subset=[TEXT_COL]).dropna(subset=[LABEL_COL]).copy()
    data = data[data[TEXT_COL].str.strip() != ""]
    data["teks_bersih"] = data[TEXT_COL].apply(bersihkan)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["bulan_no"] = data["date"].dt.month
    return data


def bagi_data(data: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    """Split 80:20 stratified (sama dengan semua milestone)."""
    return train_test_split(data["teks_bersih"], data[LABEL_COL], test_size=test_size,
                            random_state=seed, stratify=data[LABEL_COL])
