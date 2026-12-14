import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

# Set seed for reproducible results
torch.manual_seed(42)

# Prepare sample CSV if not already present
data = load_breast_cancer()
scaler = StandardScaler()
scaled_features = scaler.fit_transform(data.data)
df = pd.DataFrame(scaled_features, columns=data.feature_names)
df["target"] = data.target
df.to_csv("data.csv", index=False)


class CsvDataset(Dataset):

  def __init__(self, csv_file):
    df = pd.read_csv(csv_file)
    self.X = torch.tensor(df.iloc[:, :-1].values, dtype=torch.float32)
    self.y = torch.tensor(df.iloc[:, -1].values, dtype=torch.long)

  def __len__(self):
    return len(self.X)

  def __getitem__(self, idx):
    return self.X[idx], self.y[idx]


# Load dataset and split into train and validation sets
dataset = CsvDataset("data.csv")
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)


# Define MLP model
class MLP(nn.Module):

  def __init__(self, input_dim, num_classes):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(input_dim, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, num_classes),
    )

  def forward(self, x):
    return self.net(x)


def evaluate(model, loader):
  model.eval()
  correct = 0
  total = 0
  with torch.no_grad():
    for features, labels in loader:
      outputs = model(features)
      _, predicted = torch.max(outputs, 1)
      total += labels.size(0)
      correct += (predicted == labels).sum().item()
  return (correct / total) * 100


# Initialize model, loss function, and optimizer
model = MLP(input_dim=30, num_classes=2)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 1. Train the MLP for 30 epochs
epochs = 30
for epoch in range(epochs):
  model.train()
  for features, labels in train_loader:
    optimizer.zero_grad()
    outputs = model(features)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

val_acc_before = evaluate(model, val_loader)
print(f"Validation Accuracy before saving: {val_acc_before:.2f}%")

# 2. Save model state_dict
torch.save(model.state_dict(), "model.pt")
print("Model saved to model.pt")

# 3. Create a new model object, load state_dict, and confirm identical accuracy
loaded_model = MLP(input_dim=30, num_classes=2)
loaded_model.load_state_dict(torch.load("model.pt", weights_only=True))
loaded_model.eval()

val_acc_after = evaluate(loaded_model, val_loader)
print(f"Validation Accuracy after loading:  {val_acc_after:.2f}%")


# 4. Inference function for a single row
def predict(features):
  loaded_model.eval()
  with torch.no_grad():
    if features.dim() == 1:
      features = features.unsqueeze(0)
    logits = loaded_model(features)
    probs = torch.softmax(logits, dim=1)
    confidence, predicted_class = torch.max(probs, dim=1)
    return predicted_class.item(), confidence.item()


# Test predict() on one sample row
sample_features, actual_label = val_dataset[0]
pred_label, pred_prob = predict(sample_features)
print(
    f"Sample Prediction -> Label: {pred_label}, Probability: {pred_prob:.4f}"
    f" (Actual: {actual_label.item()})"
)

# --- Bonus Challenge: Save full checkpoint and resume training ---
checkpoint = {
    "epoch": epochs,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
}
torch.save(checkpoint, "checkpoint.pt")

# Load checkpoint and resume training for 5 more epochs
resumed_model = MLP(input_dim=30, num_classes=2)
resumed_optimizer = torch.optim.Adam(resumed_model.parameters(), lr=0.001)

saved_ckpt = torch.load("checkpoint.pt", weights_only=True)
resumed_model.load_state_dict(saved_ckpt["model_state_dict"])
resumed_optimizer.load_state_dict(saved_ckpt["optimizer_state_dict"])
start_epoch = saved_ckpt["epoch"]

for epoch in range(start_epoch, start_epoch + 5):
  resumed_model.train()
  for features, labels in train_loader:
    resumed_optimizer.zero_grad()
    outputs = resumed_model(features)
    loss = criterion(outputs, labels)
    loss.backward()
    resumed_optimizer.step()

resumed_acc = evaluate(resumed_model, val_loader)
print(f"Validation Accuracy after resuming training (35 epochs): {resumed_acc:.2f}%")