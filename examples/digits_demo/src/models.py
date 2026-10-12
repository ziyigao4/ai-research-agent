"""Training code for the demo. Editable (not protected): this is where new methods go."""

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import StandardScaler

MAX_SELF_TRAINING_ROUNDS = 5


class MajorityClass:
    def fit(self, X, y):
        values, counts = np.unique(y, return_counts=True)
        self.label_ = values[np.argmax(counts)]
        return self

    def predict(self, X):
        return np.full(len(X), self.label_)


def _base(params: dict, seed: int, n: int):
    if params["model"] == "majority":
        return MajorityClass()
    if params["model"] == "nearest_centroid":
        return NearestCentroid()
    # SGD-trained logistic regression: the seed controls shuffling, so repeated seeds measure real variance.
    return SGDClassifier(loss="log_loss", alpha=1.0 / (params["C"] * n), max_iter=30, tol=None, random_state=seed)


def fit(params: dict, X: np.ndarray, y: np.ndarray, labeled: np.ndarray, seed: int):
    """Returns (scaler, classifier, info). Only rows with labeled=True contribute labels."""
    scaler = StandardScaler().fit(X)  # unsupervised statistics over training rows only
    Xs = scaler.transform(X)
    Xl, yl = Xs[labeled], y[labeled]
    Xu = Xs[~labeled]
    clf = _base(params, seed, len(Xl)).fit(Xl, yl)
    info = {"pseudo_labels_added": 0, "rounds": 0}
    if params.get("self_training") and len(Xu) and hasattr(clf, "predict_proba"):
        remaining = np.ones(len(Xu), dtype=bool)
        for _ in range(MAX_SELF_TRAINING_ROUNDS):
            if not remaining.any():
                break
            proba = clf.predict_proba(Xu[remaining])
            confident = proba.max(axis=1) >= params["threshold"]
            if not confident.any():
                break
            idx = np.flatnonzero(remaining)[confident]
            Xl = np.vstack([Xl, Xu[idx]])
            yl = np.concatenate(
                [yl, clf.classes_[proba[confident].argmax(axis=1)]]
            )  # pseudo-labels: training signal only
            remaining[idx] = False
            clf = _base(params, seed, len(Xl)).fit(Xl, yl)
            info["pseudo_labels_added"] += int(confident.sum())
            info["rounds"] += 1
    return scaler, clf, info
