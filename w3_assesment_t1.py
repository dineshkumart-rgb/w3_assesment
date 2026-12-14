import numpy as np
import torch
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Activation & Loss Functions
# ---------------------------------------------------------
def relu(x):
    return np.maximum(0, x)

def relu_deriv(x):
    return (x > 0).astype(float)

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))

def softmax(x):
    x = np.array(x, dtype=float)
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)

def mse(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    return np.mean((y_true - y_pred) ** 2)

def cross_entropy(y_true, y_pred, eps=1e-12):
    # Binary cross-entropy for 1D/column targets & predictions
    y_true = np.array(y_true, dtype=float).reshape(-1, 1)
    y_pred = np.clip(np.array(y_pred, dtype=float).reshape(-1, 1), eps, 1.0 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))

# Test softmax
sm_out = softmax([2.0, 1.0, 0.1])
print("softmax([2.0, 1.0, 0.1]) =", np.round(sm_out, 3))

# ---------------------------------------------------------
# 2. PyTorch Autograd Verification
# ---------------------------------------------------------
w = torch.tensor(1.0, requires_grad=True)
x = torch.tensor(2.0)
b = torch.tensor(0.0, requires_grad=True)
t = torch.tensor(10.0)

loss_pt = (w * x + b - t) ** 2
loss_pt.backward()
print(f"Autograd: w.grad = {w.grad.item()}, b.grad = {b.grad.item()}")

# ---------------------------------------------------------
# 3. NumPy 2-4-1 Network on XOR (ReLU hidden, Sigmoid out)
# ---------------------------------------------------------
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

def train_xor(X, y, lr=0.5, epochs=5000, seed=42):
    rng = np.random.default_rng(seed)
    # 2 -> 4 -> 1
    W1 = rng.normal(0, 0.5, size=(2, 4))
    b1 = np.zeros((1, 4))
    W2 = rng.normal(0, 0.5, size=(4, 1))
    b2 = np.zeros((1, 1))

    losses = []
    n = X.shape[0]

    for _ in range(epochs):
        # Forward pass
        z1 = X @ W1 + b1
        a1 = relu(z1)
        z2 = a1 @ W2 + b2
        y_hat = sigmoid(z2)

        loss = cross_entropy(y, y_hat)
        losses.append(loss)

        # Backpropagation (BCE with Sigmoid output => dL/dz2 = (y_hat - y) / n)
        dz2 = (y_hat - y) / n
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ W2.T
        dz1 = da1 * relu_deriv(z1)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Gradient descent update
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

    return losses, (W1, b1, W2, b2)

losses_05, params_05 = train_xor(X, y, lr=0.5, epochs=5000)
W1, b1, W2, b2 = params_05
preds = sigmoid(relu(X @ W1 + b1) @ W2 + b2).ravel()
print("XOR predictions after training:", np.round(preds, 2))

# ---------------------------------------------------------
# 4. Learning Rate Comparison: lr = 0.01 (slow) & lr = 5 (divergence)
# ---------------------------------------------------------
losses_001, _ = train_xor(X, y, lr=0.01, epochs=5000)
losses_5, _ = train_xor(X, y, lr=5.0, epochs=5000)

plt.figure(figsize=(8, 5))
plt.plot(losses_05, label="lr = 0.5 (Good convergence)")
plt.plot(losses_001, label="lr = 0.01 (Slow learning)")
plt.plot(np.clip(losses_5, 0, 20), label="lr = 5.0 (Divergence / Oscillation)")
plt.title("XOR Loss Curve Across Learning Rates")
plt.xlabel("Epochs")
plt.ylabel("Binary Cross-Entropy Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

"""
Dropout:
1. Randomly drops a fraction of neurons during training to prevent the network from overfitting.
2. Forces remaining neurons to learn redundant, robust features independently without co-adaptation.

BatchNorm (Batch Normalization):
1. Normalizes hidden layer activations per mini-batch to keep training faster and more stable.
2. Reduces internal covariate shift and allows using slightly higher learning rates safely.

Early Stopping:
1. Stops training as soon as validation loss stops improving and begins to rise.
2. Prevents overfitting to training data so the model generalizes better on unseen data.
"""
