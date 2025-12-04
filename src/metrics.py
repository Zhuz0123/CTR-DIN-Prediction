# src/metrics.py
import numpy as np
from sklearn.metrics import roc_auc_score, log_loss


def auc_score(preds, labels):
    """
    preds: 1D numpy array / list
    labels: 1D numpy array / list
    """
    preds = np.array(preds, dtype="float32")
    labels = np.array(labels, dtype="float32")
    if len(np.unique(labels)) == 1:
        # 只有一个类别时 AUC 没意义，返回 0.5
        return 0.5
    return roc_auc_score(labels, preds)


def logloss_score(preds, labels, eps=1e-7):
    preds = np.array(preds, dtype="float32")
    labels = np.array(labels, dtype="float32")
    preds = np.clip(preds, eps, 1 - eps)
    return log_loss(labels, preds)
