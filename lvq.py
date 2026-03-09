"""
LVQ (Learning Vector Quantization) — coarse classification stage.

Classifies a match into 3 categories based on the paper:
  Class 1: Team A is stronger than Team B  (A wins historically)
  Class 2: Team A is matchable to Team B   (A draws historically)
  Class 3: Team A is weaker than Team B    (A loses historically)

Input vector: [X1, X2]
  X1 = A's average score  – B's average score
  X2 = A's average net goals – B's average net goals
"""

import numpy as np
import pickle


class LVQ:
    def __init__(self, n_classes=3, learning_rate=0.01, epochs=200):
        self.n_classes = n_classes
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None   # shape: (n_classes, n_features)
        self.class_labels = None

    def _init_weights(self, X, y):
        """Initialize weight vectors as the mean of each class."""
        n_features = X.shape[1]
        self.weights = np.zeros((self.n_classes, n_features))
        self.class_labels = np.arange(1, self.n_classes + 1)

        for i, cls in enumerate(self.class_labels):
            mask = y == cls
            if mask.sum() > 0:
                self.weights[i] = X[mask].mean(axis=0)
            else:
                self.weights[i] = X.mean(axis=0) + np.random.randn(n_features) * 0.01

    def _find_bmu(self, x):
        """Find Best Matching Unit (closest weight vector)."""
        dists = np.linalg.norm(self.weights - x, axis=1)
        return np.argmin(dists)

    def fit(self, X, y):
        """
        Train LVQ on feature matrix X and labels y.
        y must be integers in {1, 2, 3}.
        """
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=int)
        self._init_weights(X, y)

        lr = self.learning_rate
        for epoch in range(self.epochs):
            # Decay learning rate
            lr = self.learning_rate * (1 - epoch / self.epochs)
            lr = max(lr, 1e-5)

            idx = np.random.permutation(len(X))
            for i in idx:
                x_i = X[i]
                bmu_idx = self._find_bmu(x_i)
                bmu_class = self.class_labels[bmu_idx]

                if bmu_class == y[i]:
                    # Move weight toward sample
                    self.weights[bmu_idx] += lr * (x_i - self.weights[bmu_idx])
                else:
                    # Move weight away from sample
                    self.weights[bmu_idx] -= lr * (x_i - self.weights[bmu_idx])

        return self

    def predict(self, X):
        """Return class label for each sample."""
        X = np.array(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        preds = []
        for x in X:
            bmu = self._find_bmu(x)
            preds.append(self.class_labels[bmu])
        return np.array(preds)

    def predict_one(self, x):
        return int(self.predict(np.array(x).reshape(1, -1))[0])

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
