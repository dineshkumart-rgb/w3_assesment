import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Reproducibility
seed = 42
np.random.seed(seed)
torch.manual_seed(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load & scale breast cancer data
data = load_breast_cancer()
X, y = data.data.astype(np.float32), data.target.astype(np.float32)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=seed, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# 2. Custom CsvDataset
class CsvDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

train_dataset = CsvDataset(X_train, y_train)
val_dataset = CsvDataset(X_val, y_val)

# 3. DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# 4. MLP model
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, dropout_p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(x)

model = MLP(input_dim=X_train.shape[1]).to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"Params: {total_params:,}")

# 5. Training loop with Adam & Early Stopping
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

epochs = 40
patience = 7
best_val_acc = 0.0
best_epoch = 0
best_state = None
no_improve = 0

for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0.0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * len(batch_x)

    train_loss /= len(train_dataset)

    # Validation
    model.eval()
    val_preds, val_targets = [], []
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            probs = torch.sigmoid(model(batch_x))
            preds = (probs >= 0.5).float().cpu().numpy()
            val_preds.extend(preds.flatten())
            val_targets.extend(batch_y.numpy().flatten())

    val_acc = accuracy_score(val_targets, val_preds)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_epoch = epoch
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        no_improve = 0
    else:
        no_improve += 1

    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}")

    if no_improve >= patience:
        print(f"Early stopping at epoch {epoch}")
        break

print(f"Best val accuracy {best_val_acc:.2f} at epoch {best_epoch}")

# 6. Save & reload state_dict in eval mode
model_path = "task2_mlp_weights.pth"
torch.save(best_state, model_path)

reloaded_model = MLP(input_dim=X_train.shape[1]).to(device)
reloaded_model.load_state_dict(torch.load(model_path, map_location=device))
reloaded_model.eval()

reloaded_preds, reloaded_targets = [], []
with torch.no_grad():
    for batch_x, batch_y in val_loader:
        batch_x = batch_x.to(device)
        probs = torch.sigmoid(reloaded_model(batch_x))
        preds = (probs >= 0.5).float().cpu().numpy()
        reloaded_preds.extend(preds.flatten())
        reloaded_targets.extend(batch_y.numpy().flatten())

reloaded_acc = accuracy_score(reloaded_targets, reloaded_preds)
status = "identical" if abs(reloaded_acc - best_val_acc) < 1e-6 else "different"
print(f"Reloaded model accuracy: {reloaded_acc:.2f} ({status})")

# 7. Compare with scikit-learn Logistic Regression
lr_model = LogisticRegression(max_iter=1000, random_state=seed)
lr_model.fit(X_train, y_train)
lr_acc = accuracy_score(y_val, lr_model.predict(X_val))
print(f"Logistic Regression val accuracy: {lr_acc:.4f}")