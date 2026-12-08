from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelBinarizer, LabelEncoder


class PLSDAClassifier(BaseEstimator, ClassifierMixin):
    """PLS-DA binario usando PLSRegression e limiar em 0.5."""

    def __init__(self, n_components: int = 2):
        self.n_components = n_components

    def fit(self, X, y):
        self.label_encoder_ = LabelEncoder()
        y_encoded = self.label_encoder_.fit_transform(y)
        if len(self.label_encoder_.classes_) != 2:
            raise ValueError("PLS-DA nesta implementacao espera apenas duas classes.")

        self.pls_ = PLSRegression(n_components=self.n_components)
        self.pls_.fit(X, y_encoded)
        return self

    def predict(self, X):
        scores = self.pls_.predict(X).ravel()
        predicted = (scores >= 0.5).astype(int)
        return self.label_encoder_.inverse_transform(predicted)


class PLSDAMulticlass(BaseEstimator, ClassifierMixin):
    def __init__(self, n_components: int = 10):
        self.n_components = n_components

    def fit(self, X, y):
        self.lb_ = LabelBinarizer()
        Y = self.lb_.fit_transform(y)

        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)

        self.classes_ = self.lb_.classes_
        self.models_ = []

        for i in range(Y.shape[1]):
            pls = PLSRegression(
                n_components=min(
                    self.n_components,
                    X.shape[0] - 1,
                    X.shape[1],
                )
            )
            pls.fit(X, Y[:, i])
            self.models_.append(pls)

        return self

    def _class_scores(self, X):
        scores = np.column_stack([model.predict(X).ravel() for model in self.models_])
        # Com 2 classes o LabelBinarizer gera uma unica coluna (1 = classes_[1]);
        # sem esta coluna extra o argmax sempre escolheria classes_[0].
        if len(self.classes_) == 2 and scores.shape[1] == 1:
            scores = np.column_stack([1 - scores[:, 0], scores[:, 0]])
        return scores

    def predict(self, X):
        idx = np.argmax(self._class_scores(X), axis=1)
        return self.classes_[idx]

    def predict_proba(self, X):
        scores = np.maximum(self._class_scores(X), 0)

        row_sum = scores.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1

        return scores / row_sum


def make_svm_linear():
    return SVC(kernel="linear", gamma="scale")


def make_svm_rbf():
    return SVC(kernel="rbf", gamma="scale")


def make_svm_poly():
    return SVC(kernel="poly", gamma="scale")


def make_svm_sigmoid():
    return SVC(kernel="sigmoid", gamma="scale")


def make_random_forest():
    return RandomForestClassifier(n_estimators=200, random_state=42)


def build_binary_model_registry(include_cnn: bool = False):
    models = {
        "svm_linear": make_svm_linear(),
        "svm_rbf": make_svm_rbf(),
        "svm_poly": make_svm_poly(),
        "svm_sigmoid": make_svm_sigmoid(),
        "random_forest": make_random_forest(),
        "pls_da": PLSDAClassifier(n_components=2),
    }

    return models


def build_multiclass_model_registry(include_cnn: bool = False):
    models = {
        "pls_da": PLSDAMulticlass(n_components=10),
    }

    return models


__all__ = [
    "build_binary_model_registry",
    "build_multiclass_model_registry",
    "make_random_forest",
    "make_svm_linear",
    "make_svm_poly",
    "make_svm_rbf",
    "make_svm_sigmoid",
    "PLSDAClassifier",
    "PLSDAMulticlass",
]