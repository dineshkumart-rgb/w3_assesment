import matplotlib.pyplot as plt
import numpy as np

# 1. Softmax function and test on [2.0, 1.0, 0.1]
def softmax(logits):
    exp_vals = np.exp(logits - np.max(logits))
    return exp_vals / np.sum(exp_vals)

logits = np.array([2.0, 1.0, 0.1])
probs = softmax(logits)
print("Softmax probabilities:", np.round(probs, 3))
print("Softmax sum:", np.sum(probs))

# Activation functions
def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

# Bonus Challenge: Leaky ReLU
def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

# 2. Plot ReLU, Sigmoid, and Tanh on [-6, 6] in one chart
x_vals = np.linspace(-6, 6, 400)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(x_vals, relu(x_vals), label="ReLU")
plt.plot(x_vals, sigmoid(x_vals), label="Sigmoid")
plt.plot(x_vals, tanh(x_vals), label="Tanh")
plt.title("ReLU, Sigmoid, and Tanh (-6 to 6)")
plt.xlabel("Input (x)")
plt.ylabel("Output")
plt.grid(True)
plt.legend()

# Bonus plot: Leaky ReLU vs ReLU
plt.subplot(1, 2, 2)
plt.plot(x_vals, relu(x_vals), label="ReLU")
plt.plot(x_vals, leaky_relu(x_vals, alpha=0.01), label="Leaky ReLU (alpha=0.01)", linestyle="--")
plt.title("Bonus Challenge: ReLU vs Leaky ReLU")
plt.xlabel("Input (x)")
plt.ylabel("Output")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()

# 3. MSE and Cross-Entropy functions tested on 3 predictions
def mse(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    return np.mean((y_true - y_pred) ** 2)

def cross_entropy(y_true, y_prob):
    y_true = np.array(y_true, dtype=float)
    y_prob = np.clip(np.array(y_prob, dtype=float), 1e-12, 1.0 - 1e-12)
    return -np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))

y_true_3 = [1, 0, 1]
y_pred_3 = [0.9, 0.2, 0.8]

print("\n3-sample MSE:", round(mse(y_true_3, y_pred_3), 4))
print("3-sample Cross-Entropy:", round(cross_entropy(y_true_3, y_pred_3), 4))

# 4. Confident wrong prediction vs uncertain prediction cross-entropy
confident_wrong_loss = cross_entropy([1], [0.001])
uncertain_loss = cross_entropy([1], [0.5])

print("\nConfident wrong prediction cross-entropy (y_true=1, y_prob=0.001):", round(confident_wrong_loss, 4))
print("Uncertain prediction cross-entropy (y_true=1, y_prob=0.5):", round(uncertain_loss, 4))