import time
import pandas as pd
from sklearn.datasets import load_breast_cancer
import torch
from torch.utils.data import DataLoader, Dataset, random_split

# Save sample dataset to CSV if a local CSV file is not already present
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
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


dataset = CsvDataset("data.csv")
print(f"Dataset size: {len(dataset)}")

loader = DataLoader(dataset, batch_size=32, shuffle=True)
features, labels = next(iter(loader))
print(f"batch features: {features.shape}")

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
print(
    f"Train size: {len(train_dataset)} | Validation size: {len(val_dataset)}"
)

batch_count = 0
for batch_x, batch_y in loader:
  batch_count += 1
print(f"batches: {batch_count}")

if __name__ == "__main__":
  for workers in [0, 2]:
    start_time = time.time()
    test_loader = DataLoader(
        dataset, batch_size=32, shuffle=True, num_workers=workers
    )
    for _ in test_loader:
      pass
    end_time = time.time()
    print(f"num_workers={workers} time: {end_time - start_time:.4f}s")