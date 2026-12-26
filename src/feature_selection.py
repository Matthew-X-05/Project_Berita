"""Seleksi fitur chi-square yang di-fit per fold (diuji di M3/M4; tidak dipakai pada model final)."""
from scipy.sparse import hstack, csr_matrix
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import StandardScaler


def buat_fold_fitur(vec, X_teks, y, splits, data=None, num_cols=None, k=None):
    """Untuk tiap fold: TF-IDF, (opsional) chi2 top-k, dan scaler fitur numerik di-fit pada bagian latih fold saja."""
    N = data.loc[X_teks.index, num_cols].values.astype(float) if num_cols else None
    hasil = []
    for tr, va in splits:
        v = clone(vec)
        A = v.fit_transform(X_teks.iloc[tr]); B = v.transform(X_teks.iloc[va])
        if k:
            sel = SelectKBest(chi2, k=k).fit(A, y.iloc[tr]); A, B = sel.transform(A), sel.transform(B)
        if num_cols:
            sc = StandardScaler().fit(N[tr])
            A = hstack([A, csr_matrix(sc.transform(N[tr]))]).tocsr()
            B = hstack([B, csr_matrix(sc.transform(N[va]))]).tocsr()
        hasil.append((A, B, tr, va))
    return hasil
