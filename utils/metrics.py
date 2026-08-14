"""Evaluation metrics for regression and classification tasks."""
import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, precision_score, recall_score, \
    f1_score


def RSE(true, pred):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(true, pred):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean()


def MAE(true, pred):
    return np.mean(np.abs(pred - true))


def MSE(true, pred):
    return np.mean((pred - true) ** 2)


def RMSE(true, pred):
    return np.sqrt(MSE(pred, true))


def MAPE(true, pred):
    return np.mean(np.abs((pred - true) / true))


def MSPE(true, pred):
    return np.mean(np.square((pred - true) / true))


# Pearson correlation coefficient
def COR(true, pred):
    return pearsonr(true, pred)[0]


def AUC(true, pred):
    preds = []
    trues = []
    for i in range(pred.shape[0]):
        preds.append(pred[i])
    for i in range(true.shape[0]):
        trues.append(int(true[i]))
    return roc_auc_score(trues, preds)


def metric(task, true, pred):
    mae = MAE(true, pred)
    mse = MSE(true, pred)
    cor = COR(true, pred)

    if task == "r":
        acc = 0
        auc = 0
        spe = 0
        sen = 0
    else:
        auc = AUC(true, pred)

        preds = []
        trues = []
        for i in range(pred.shape[0]):
            if pred[i] > 0.5:
                preds.append(1)
            else:
                preds.append(0)
        for i in range(true.shape[0]):
            trues.append(int(true[i]))

        acc = accuracy_score(trues, preds)

        cm = confusion_matrix(trues, preds)
        TN, FP, FN, TP = cm.ravel()
        spe = TN / (TN + FP)
        sen = TP / (TP + FN)

    return mse, mae, cor, acc, auc, spe, sen
