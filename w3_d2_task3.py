import torch
import torch.nn as nn

# 1. Define MLP class with (Linear, ReLU, Dropout, Linear)
class MLP(nn.Module):
    def __init__(self, in_features=16, hidden_features=32, out_features=2, dropout_p=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_features, out_features),
        )

    def forward(self, x):
        return self.net(x)


model = MLP(in_features=16, hidden_features=32, out_features=2, dropout_p=0.5)

# 2. Print model architecture and total parameter count
print("Model Architecture:")
print(model)

total_params = sum(p.numel() for p in model.parameters())
print(f"\nTotal trainable parameters: {total_params}")

# 3. nn.Embedding(10, 4) on a tensor of indices and print output shape
embedding = nn.Embedding(num_embeddings=10, embedding_dim=4)
indices = torch.tensor([[1, 4, 7], [2, 0, 9]], dtype=torch.long)
emb_out = embedding(indices)
print(f"\nEmbedding input shape: {indices.shape} -> output shape: {emb_out.shape}")

# 4. nn.BatchNorm1d on a batch of shape (8, 16) and print mean and std per feature
bn = nn.BatchNorm1d(num_features=16)
batch = torch.randn(8, 16) * 3.0 + 2.0
bn_out = bn(batch)

mean_per_feature = bn_out.mean(dim=0)
std_per_feature = bn_out.std(dim=0, unbiased=False)

print(f"\nBatchNorm1d output shape: {bn_out.shape}")
print("Mean per feature (approx 0):", torch.round(mean_per_feature, decimals=4))
print("Std per feature (approx 1):", torch.round(std_per_feature, decimals=4))

# 5. Demonstrate model.train() vs model.eval()
model.train()
print("\nTraining mode active (Dropout enabled):", model.training)

model.eval()
print("Evaluation mode active (Dropout disabled):", model.training)