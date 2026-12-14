import copy
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# 1. Load breast_cancer dataset, split into train/val/test, scale, and convert to tensors
data = load_breast_cancer()
X, y = data.data, data.target

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1765, random_state=42, stratify=y_temp
)  # ~70% train, ~15% val, ~15% test

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

# Define binary classifier model
model = nn.Sequential(
    nn.Linear(X_train_t.shape[1], 32),
    nn.ReLU(),
    nn.Linear(32, 1),
)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

# Bonus Challenge: Early stopping and best weights tracking
epochs = 50
patience = 10
best_val_loss = float("inf")
best_weights = copy.deepcopy(model.state_dict())
epochs_no_improve = 0

train_losses = []
val_accuracies = []

# 2. Training loop: zero_grad() -> forward -> loss -> backward() -> step()
for epoch in range(1, epochs + 1):
    model.train()
    optimizer.zero_grad()

    logits = model(X_train_t)
    loss = criterion(logits, y_train_t)

    loss.backward()
    optimizer.step()

    # Track validation loss and accuracy every epoch
    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_t)
        val_loss = criterion(val_logits, y_val_t).item()
        val_probs = torch.sigmoid(val_logits)
        val_preds = (val_probs >= 0.5).float()
        val_acc = (val_preds == y_val_t).float().mean().item()

    train_losses.append(loss.item())
    val_accuracies.append(val_acc)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_weights = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:2d}: train loss {loss.item():.4f}, val accuracy {val_acc:.4f}")

    if epochs_no_improve >= patience:
        print(f"\nEarly stopping triggered at epoch {epoch}.")
        break

# Load best weights and save to disk
model.load_state_dict(best_weights)
torch.save(model.state_dict(), "best_breast_cancer_model.pth")
print("\nSaved best model weights to 'best_breast_cancer_model.pth'")

# 3. Plot training loss and validation accuracy every epoch
epoch_range = range(1, len(train_losses) + 1)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(epoch_range, train_losses, label="Train Loss")
plt.title("Training Loss per Epoch")
plt.xlabel("Epoch")
plt.ylabel("BCEWithLogitsLoss")
plt.grid(True)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epoch_range, val_accuracies, label="Val Accuracy", color="orange")
plt.title("Validation Accuracy per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()

# 4. Evaluate on the test set inside torch.no_grad() and model.eval()
model.eval()
with torch.no_grad():
    test_logits = model(X_test_t)
    test_probs = torch.sigmoid(test_logits)
    test_preds = (test_probs >= 0.5).float()
    test_acc = (test_preds == y_test_t).float().mean().item()

print(f"\nPyTorch Neural Net Test Accuracy: {test_acc:.4f}")

# 5. Compare with Week 2 scikit-learn Logistic Regression
clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train_scaled, y_train)
sklearn_test_preds = clf.predict(X_test_scaled)
sklearn_test_acc = accuracy_score(y_test, sklearn_test_preds)

print(f"Scikit-Learn Logistic Regression Test Accuracy: {sklearn_test_acc:.4f}")