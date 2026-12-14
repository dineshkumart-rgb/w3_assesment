import numpy as np

np.random.seed(1)

W1 = np.random.randn(3, 4)
b1 = np.zeros(4)

W2 = np.random.randn(4, 1)
b2 = np.zeros(1)

print("Shapes:")
print(f"W1: {W1.shape}, b1: {b1.shape}, W2: {W2.shape}, b2: {b2.shape}")


def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def forward(x):
    z1 = np.dot(x, W1) + b1
    a1 = relu(z1)

    z2 = np.dot(a1, W2) + b2
    a2 = sigmoid(z2)

    return a1, a2


x_input = np.array([0.5, -1.2, 3.0])
hidden_values, output_prob = forward(x_input)

print("Hidden Layer Values (ReLU):", hidden_values)
print("Output Probability (Sigmoid):", output_prob[0])