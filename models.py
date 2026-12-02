"""Three classifiers (rule-based, KNN from scratch, ensemble) and a trend forecaster."""
import numpy as np
from data_generator import FEATURES, LABELS


class MinMaxScaler:
    def fit(self, X):
        self.lo, self.hi = X.min(axis=0), X.max(axis=0)
        self.span = np.where(self.hi - self.lo == 0, 1, self.hi - self.lo)
        return self

    def transform(self, X):
        return (X - self.lo) / self.span


def composite_score(X):
    """Weighted readiness score (0-100) from [prev, attendance, assignment, study]."""
    X = np.atleast_2d(X)
    return (0.35 * X[:, 0] + 0.25 * X[:, 2] + 0.25 * X[:, 1]
            + 0.15 * np.minimum(X[:, 3] * 3, 100))


class RuleBasedClassifier:
    """Expert-system baseline: thresholds on a weighted score."""
    def __init__(self, poor_below=58, good_above=68):
        self.poor_below, self.good_above = poor_below, good_above

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        s = composite_score(X)
        P = np.zeros((len(s), 3))
        P[s < self.poor_below, 0] = 1
        P[(s >= self.poor_below) & (s <= self.good_above), 1] = 1
        P[s > self.good_above, 2] = 1
        return P

    def predict(self, X):
        return np.array(LABELS)[self.predict_proba(X).argmax(axis=1)]


class KNNClassifier:
    """K-Nearest Neighbours with distance-weighted voting, NumPy only."""
    def __init__(self, k=7):
        self.k = k
        self.scaler = MinMaxScaler()

    def fit(self, X, y):
        self.X = self.scaler.fit(X).transform(X)
        self.y = np.array([LABELS.index(v) for v in y])
        return self

    def predict_proba(self, X):
        Z = self.scaler.transform(np.atleast_2d(X))
        d = np.sqrt(((Z[:, None, :] - self.X[None, :, :]) ** 2).sum(axis=2))
        idx = np.argsort(d, axis=1)[:, :self.k]
        P = np.zeros((len(Z), 3))
        for i, row in enumerate(idx):
            for j in row:
                P[i, self.y[j]] += 1 / (d[i, j] + 1e-6)
        return P / P.sum(axis=1, keepdims=True)

    def predict(self, X):
        return np.array(LABELS)[self.predict_proba(X).argmax(axis=1)]


class EnsembleClassifier:
    """Weighted blend of rule-based and KNN probabilities."""
    def __init__(self, w_knn=0.6, k=7):
        self.w = w_knn
        self.rule, self.knn = RuleBasedClassifier(), KNNClassifier(k)

    def fit(self, X, y):
        self.knn.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.w * self.knn.predict_proba(X) + (1 - self.w) * self.rule.predict_proba(X)

    def predict(self, X):
        return np.array(LABELS)[self.predict_proba(X).argmax(axis=1)]


class TrendForecaster:
    """Least-squares line through term scores to forecast the next term."""
    def fit_predict(self, term_scores):
        t = np.arange(len(term_scores))
        slope, intercept = np.polyfit(t, term_scores, 1)
        nxt = float(np.clip(slope * len(term_scores) + intercept, 0, 100))
        return nxt, float(slope)


def to_matrix(df):
    return df[FEATURES].to_numpy(dtype=float)
