"""
logistic_regression.py
======================
Logistic Regression — implemented from scratch using only NumPy.

This is NOT using sklearn. Every piece — sigmoid, cost function, gradient descent,
predictions — is written by hand so you understand what's happening inside.

Why Logistic Regression for diabetes prediction?
-------------------------------------------------
Logistic Regression is a classification algorithm. Unlike Linear Regression which
predicts continuous values (house prices), Logistic Regression predicts probabilities
that map to binary outcomes: diabetic (1) or not diabetic (0).

The key idea: take the linear equation (w·x + b), pass it through a sigmoid function
to squash the output between 0 and 1, and interpret that as a probability.

Math behind it:
---------------
1. Linear combination:     z = w · x + b
2. Sigmoid activation:     σ(z) = 1 / (1 + e^(-z))
3. Prediction:             ŷ = σ(w · x + b)     →  probability of class 1
4. Decision:               if ŷ >= 0.5 → class 1 (diabetic)
                           if ŷ <  0.5 → class 0 (not diabetic)

Loss function (Binary Cross-Entropy):
-------------------------------------
For a single sample:
    L(ŷ, y) = -[y · log(ŷ) + (1 - y) · log(1 - ŷ)]

Intuition:
- If y = 1 and ŷ is close to 1 → loss is small  (correct, confident)
- If y = 1 and ŷ is close to 0 → loss is huge    (wrong, confident)
- Same logic flipped for y = 0

Cost function (average over all samples):
    J(w, b) = -(1/m) Σ [y · log(ŷ) + (1 - y) · log(1 - ŷ)]

Gradient Descent:
-----------------
We update weights to minimize the cost:
    w = w - α · ∂J/∂w
    b = b - α · ∂J/∂b

Where:
    ∂J/∂w = (1/m) · Xᵀ · (ŷ - y)
    ∂J/∂b = (1/m) · Σ(ŷ - y)

These gradients look identical to Linear Regression — the only difference is that
ŷ is passed through the sigmoid. That's the beauty of it.
"""

import numpy as np


class LogisticRegression:
    """
    Binary classifier using Logistic Regression, built from scratch.
    
    Parameters
    ----------
    learning_rate : float
        Step size for gradient descent. Too high → overshoots. Too low → slow.
        Default 0.01 works well for most scaled datasets.
    
    n_iterations : int
        Number of gradient descent steps. More iterations = more time to converge.
        Default 1000 is usually enough for small datasets.
    
    Attributes
    ----------
    weights : np.ndarray
        Learned feature weights (one per feature).
    bias : float
        Learned bias term (intercept).
    cost_history : list
        Cost at each iteration — useful for plotting the learning curve.
    """

    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.cost_history = []

    # ── Sigmoid Function ─────────────────────────────────────────────────
    def _sigmoid(self, z):
        """
        σ(z) = 1 / (1 + e^(-z))
        
        Maps any real number to (0, 1).
        - Large positive z → σ(z) ≈ 1
        - Large negative z → σ(z) ≈ 0
        - z = 0            → σ(z) = 0.5
        
        We clip z to [-500, 500] to prevent overflow in exp().
        """
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    # ── Cost Function (Binary Cross-Entropy) ─────────────────────────────
    def _compute_cost(self, y_true, y_pred):
        """
        J(w, b) = -(1/m) Σ [y·log(ŷ) + (1-y)·log(1-ŷ)]
        
        We clip y_pred to [1e-15, 1-1e-15] to avoid log(0) which is -infinity.
        
        Parameters
        ----------
        y_true : array of shape (m,) — actual labels (0 or 1)
        y_pred : array of shape (m,) — predicted probabilities
        
        Returns
        -------
        float — the average cross-entropy loss
        """
        m = len(y_true)

        # Clip to prevent log(0) — numerical stability trick
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)

        # Binary cross-entropy formula
        cost = -(1 / m) * np.sum(
            y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
        )
        return cost

    # ── Training (Gradient Descent) ──────────────────────────────────────
    def fit(self, X, y):
        """
        Train the model using gradient descent.
        
        Steps per iteration:
        1. Forward pass:  z = X·w + b,  ŷ = σ(z)
        2. Compute cost:  J = cross_entropy(y, ŷ)
        3. Compute gradients: dw = (1/m)·Xᵀ·(ŷ - y),  db = (1/m)·Σ(ŷ - y)
        4. Update params:  w -= α·dw,  b -= α·db
        
        Parameters
        ----------
        X : np.ndarray of shape (m, n) — training features (m samples, n features)
        y : np.ndarray of shape (m,) — training labels (0 or 1)
        
        Returns
        -------
        self — so you can chain: model.fit(X, y).predict(X_test)
        """
        m, n = X.shape  # m = number of samples, n = number of features

        # Initialize weights to zeros — a common starting point
        # (random init works too, but zeros are fine for logistic regression)
        self.weights = np.zeros(n)
        self.bias = 0.0
        self.cost_history = []

        for i in range(self.n_iterations):
            # ── Step 1: Forward pass ──
            z = np.dot(X, self.weights) + self.bias  # linear combination
            y_pred = self._sigmoid(z)                 # squeeze to (0, 1)

            # ── Step 2: Compute cost ──
            cost = self._compute_cost(y, y_pred)
            self.cost_history.append(cost)

            # ── Step 3: Compute gradients ──
            # The error signal: how far off each prediction is
            error = y_pred - y  # shape: (m,)

            # Gradient for weights: (1/m) · Xᵀ · error
            #   - Each feature's gradient = how much that feature contributed to error
            dw = (1 / m) * np.dot(X.T, error)  # shape: (n,)

            # Gradient for bias: (1/m) · sum(error)
            #   - Bias gradient = average error across all samples
            db = (1 / m) * np.sum(error)  # scalar

            # ── Step 4: Update parameters ──
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # Print progress every 100 iterations
            if (i + 1) % 100 == 0:
                print(f"  Iteration {i+1}/{self.n_iterations} — Cost: {cost:.6f}")

        return self

    # ── Predict Probabilities ────────────────────────────────────────────
    def predict_proba(self, X):
        """
        Return the probability of class 1 (diabetic) for each sample.
        
        Parameters
        ----------
        X : np.ndarray of shape (m, n) — input features
        
        Returns
        -------
        np.ndarray of shape (m,) — probabilities between 0 and 1
        """
        z = np.dot(X, self.weights) + self.bias
        return self._sigmoid(z)

    # ── Predict Class Labels ─────────────────────────────────────────────
    def predict(self, X, threshold=0.5):
        """
        Return binary predictions: 1 (diabetic) or 0 (not diabetic).
        
        The threshold is 0.5 by default — if probability >= 0.5, predict 1.
        You can adjust this: lower threshold = more sensitive (catches more
        diabetic cases but more false positives). Higher = more specific.
        
        Parameters
        ----------
        X : np.ndarray of shape (m, n)
        threshold : float — decision boundary (default 0.5)
        
        Returns
        -------
        np.ndarray of shape (m,) — predicted class labels (0 or 1)
        """
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)

    # ── Model Summary ────────────────────────────────────────────────────
    def summary(self, feature_names=None):
        """
        Print a summary of learned parameters.
        
        Shows each feature's weight and what it means:
        - Positive weight → higher value of that feature pushes toward class 1
        - Negative weight → higher value pushes toward class 0
        - Larger absolute weight → more influential feature
        """
        print("\n" + "=" * 55)
        print("  LOGISTIC REGRESSION MODEL SUMMARY")
        print("=" * 55)
        print(f"  Learning rate:   {self.learning_rate}")
        print(f"  Iterations:      {self.n_iterations}")
        print(f"  Final cost:      {self.cost_history[-1]:.6f}")
        print(f"  Bias (b):        {self.bias:.6f}")
        print("-" * 55)
        print(f"  {'Feature':<30} {'Weight':>10}")
        print("-" * 55)

        names = feature_names if feature_names else [f"x_{i}" for i in range(len(self.weights))]
        
        # Sort by absolute weight to show most important features first
        sorted_idx = np.argsort(np.abs(self.weights))[::-1]
        for idx in sorted_idx:
            direction = "↑ diabetic" if self.weights[idx] > 0 else "↓ not diabetic"
            print(f"  {names[idx]:<30} {self.weights[idx]:>+10.6f}  ({direction})")
        
        print("=" * 55)
