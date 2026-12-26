"""Visualisasi hasil."""
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_confusion(y_true, y_pred, labels, path=None):
    cm = confusion_matrix(y_true, y_pred, labels=labels); cmn = cm / cm.sum(1, keepdims=True)
    plt.figure(figsize=(8, 6)); sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Prediksi"); plt.ylabel("Asli"); plt.title("Confusion matrix (proporsi per kelas asli)"); plt.tight_layout()
    if path: plt.savefig(path, dpi=120)
    plt.show()
