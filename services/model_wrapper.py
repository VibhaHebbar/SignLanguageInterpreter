"""ModelWrapper for joblib unpickling in the Flask app."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class ModelWrapper:
    def __init__(self, scaler: StandardScaler, classifier: SVC, classes_: np.ndarray) -> None:
        self.scaler = scaler
        self.classifier = classifier
        self.classes_ = np.asarray(classes_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self.classifier.predict(self.scaler.transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self.classifier.predict_proba(self.scaler.transform(X))