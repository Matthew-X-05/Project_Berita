# Random state
Seluruh proses acak memakai **seed 42**:
- pembagian data latih/uji (`train_test_split(..., random_state=42, stratify=...)`);
- folds validasi silang (`StratifiedKFold(5, shuffle=True, random_state=42)`) yang **sama** untuk semua model dan milestone;
- model (`random_state=42` pada LinearSVC, LogisticRegression, SGDClassifier);
- sampler Optuna (`TPESampler(seed=42)`) dan `RandomizedSearchCV(random_state=42)`;
- bootstrap interval kepercayaan (`RandomState(42)`).
Verifikasi: melatih ulang model final dari nol menghasilkan prediksi identik pada seluruh data uji.
