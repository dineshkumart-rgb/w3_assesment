import numpy as np
import torch

# 1. Create tensors and print shape, dtype, and device
t_tensor = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
t_zeros = torch.zeros((2, 3))
t_ones = torch.ones((3, 4))
t_arange = torch.arange(0, 12)
t_randn = torch.randn((4, 2))

for name, tensor in [
    ("t_tensor", t_tensor),
    ("t_zeros", t_zeros),
    ("t_ones", t_ones),
    ("t_arange", t_arange),
    ("t_randn", t_randn),
]:
    print(f"{name}: shape={tensor.shape}, dtype={tensor.dtype}, device={tensor.device}")

# 2. Slicing, reshaping (.view() and .reshape()), and transpose
print("\nFirst row of t_tensor:", t_tensor[0, :])
print("Second column of t_tensor:", t_tensor[:, 1])

reshaped_view = t_arange.view(3, 4)
reshaped_func = t_arange.reshape(2, 6)
transposed_tensor = t_tensor.T  # or t_tensor.transpose(0, 1)

print("view(3, 4) shape:", reshaped_view.shape)
print("reshape(2, 6) shape:", reshaped_func.shape)
print("Transpose shape:", transposed_tensor.shape)

# 3. Matrix multiplication (@ and torch.matmul) for (3x4) and (4x2) -> (3x2)
a = torch.randn(3, 4)
b = torch.randn(4, 2)

res_at = a @ b
res_matmul = torch.matmul(a, b)

print("\n(3x4) @ (4x2) ->", res_at.shape)
print("torch.matmul shape ->", res_matmul.shape)

# 4. Convert between NumPy and PyTorch tensors
np_array = np.array([[10.0, 20.0], [30.0, 40.0]])
tensor_from_np = torch.from_numpy(np_array)
back_to_np = tensor_from_np.numpy()

print("\nTensor from NumPy:", tensor_from_np.shape, tensor_from_np.dtype)
print("Back to NumPy type:", type(back_to_np), back_to_np.shape)

# 5. Move tensor to GPU if available, otherwise confirm CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
moved_tensor = res_at.to(device)
print(f"\nDevice: {device}")
print("Moved tensor device:", moved_tensor.device)