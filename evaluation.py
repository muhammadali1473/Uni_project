"""Train/test split, accuracy, confusion matrix, per-class recall, k-fold CV."""
import numpy as np
from data_generator import LABELS


def train_test_split(df, test_size=0.25, seed=1):
    idx = np.random.default_rng(seed).permutation(len(df))
    cut = int(len(df) * (1 - test_size))
    return df.iloc[idx[:cut]], df.iloc[idx[cut:]]


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix(y_true, y_pred):
    M = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, y_pred):
        M[LABELS.index(t), LABELS.index(p)] += 1
    return M


def recall_per_class(M):
    return M.diagonal() / np.maximum(M.sum(axis=1), 1)


def k_fold_accuracy(make_model, df, to_matrix, folds=5, seed=3):
    idx = np.random.default_rng(seed).permutation(len(df))
    scores = []
    for part in np.array_split(idx, folds):
        test = df.iloc[part]
        train = df.drop(df.index[part])
        m = make_model().fit(to_matrix(train), train["label"])
        scores.append(accuracy(test["label"], m.predict(to_matrix(test))))
    return float(np.mean(scores)), float(np.std(scores))
