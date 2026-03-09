"""
Back-Propagation Neural Network — fine prediction stage.

Architecture (per paper):
  Input layer:  14 units  (7 features × 2 teams)
  Hidden layer: 10-20 units
  Output layer: 3 units   [P_win, P_draw, P_lose]

Each team has 3 BP nets:
  - Stronger BP  (used when team is stronger than opponent)
  - Matchable BP (used when teams are evenly matched)
  - Weaker BP    (used when team is weaker than opponent)
"""

import numpy as np
import pickle


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def sigmoid_deriv(out):
    return out * (1.0 - out)


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


class BPNet:
    def __init__(self, n_input=14, n_hidden=15, n_output=3,
                 learning_rate=0.05, momentum=0.9, epochs=500):
        self.n_input = n_input
        self.n_hidden = n_hidden
        self.n_output = n_output
        self.lr = learning_rate
        self.momentum = momentum
        self.epochs = epochs

        self._init_weights()

    def _init_weights(self):
        # Xavier initialization
        lim1 = np.sqrt(6 / (self.n_input + self.n_hidden))
        lim2 = np.sqrt(6 / (self.n_hidden + self.n_output))

        self.W1 = np.random.uniform(-lim1, lim1, (self.n_hidden, self.n_input))
        self.b1 = np.zeros(self.n_hidden)
        self.W2 = np.random.uniform(-lim2, lim2, (self.n_output, self.n_hidden))
        self.b2 = np.zeros(self.n_output)

        # Momentum terms
        self.dW1_prev = np.zeros_like(self.W1)
        self.db1_prev = np.zeros_like(self.b1)
        self.dW2_prev = np.zeros_like(self.W2)
        self.db2_prev = np.zeros_like(self.b2)

    def forward(self, x):
        """Forward pass. Returns (h_out, out)."""
        z1 = self.W1 @ x + self.b1
        h = sigmoid(z1)
        z2 = self.W2 @ h + self.b2
        out = sigmoid(z2)
        return h, out

    def _backward(self, x, target, h, out):
        """Backpropagation. Returns weight deltas."""
        error = out - target
        delta2 = error * sigmoid_deriv(out)

        dW2 = np.outer(delta2, h)
        db2 = delta2

        delta1 = (self.W2.T @ delta2) * sigmoid_deriv(h)
        dW1 = np.outer(delta1, x)
        db1 = delta1

        return dW1, db1, dW2, db2

    def fit(self, X, y, verbose=False):
        """
        Train on samples X (n_samples × 14) and targets y (n_samples × 3).
        """
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)
        n = len(X)

        for epoch in range(self.epochs):
            total_loss = 0
            idx = np.random.permutation(n)
            for i in idx:
                xi = X[i]
                ti = y[i]
                h, out = self.forward(xi)
                total_loss += 0.5 * np.sum((out - ti) ** 2)

                dW1, db1, dW2, db2 = self._backward(xi, ti, h, out)

                # Gradient update with momentum
                self.dW1_prev = self.momentum * self.dW1_prev - self.lr * dW1
                self.db1_prev = self.momentum * self.db1_prev - self.lr * db1
                self.dW2_prev = self.momentum * self.dW2_prev - self.lr * dW2
                self.db2_prev = self.momentum * self.db2_prev - self.lr * db2

                self.W1 += self.dW1_prev
                self.b1 += self.db1_prev
                self.W2 += self.dW2_prev
                self.b2 += self.db2_prev

            if verbose and epoch % 100 == 0:
                print(f"  Epoch {epoch:4d}  Loss: {total_loss/n:.4f}")

        return self

    def predict_proba(self, x):
        """Return [P_win, P_draw, P_lose] probabilities."""
        x = np.array(x, dtype=float)
        _, out = self.forward(x)
        # Normalize to sum to 1
        out = np.clip(out, 1e-8, None)
        return out / out.sum()

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            return pickle.load(f)


class TeamBPSet:
    """
    Set of 3 BP nets for one team:
      nets[0] = Stronger BP  (class 1)
      nets[1] = Matchable BP (class 2)
      nets[2] = Weaker BP    (class 3)
    """
    def __init__(self, **bp_kwargs):
        self.nets = [BPNet(**bp_kwargs) for _ in range(3)]
        self.class_to_idx = {1: 0, 2: 1, 3: 2}

    def get_net(self, lvq_class):
        return self.nets[self.class_to_idx[lvq_class]]

    def fit_net(self, lvq_class, X, y, verbose=False):
        idx = self.class_to_idx[lvq_class]
        if len(X) > 0:
            self.nets[idx].fit(X, y, verbose=verbose)

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
