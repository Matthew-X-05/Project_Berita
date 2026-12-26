"""Definisi model kandidat dan model final."""
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB, MultinomialNB, BernoulliNB
from sklearn.svm import LinearSVC

SEED = 42


def baseline():
    """Baseline M1: Logistic Regression dengan class_weight balanced (dipasangkan dengan TF-IDF 5.000 fitur)."""
    return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)


def kandidat():
    return {
        "MultinomialNB": MultinomialNB(alpha=0.1), "ComplementNB": ComplementNB(alpha=0.3), "BernoulliNB": BernoulliNB(alpha=0.3),
        "LinearSVC": LinearSVC(C=0.3, max_iter=20000, random_state=SEED),
        "LogReg C=10": LogisticRegression(C=10, max_iter=300, random_state=SEED),
        "SGD (hinge, elasticnet)": SGDClassifier(loss="hinge", penalty="elasticnet", alpha=9.39e-6, l1_ratio=0.212,
                                                 max_iter=30, tol=1e-4, random_state=SEED),
    }


def model_final():
    """Model final hasil tuning M6: LinearSVC C=1,0 tanpa class_weight."""
    return LinearSVC(C=1.0, max_iter=20000, random_state=SEED)
