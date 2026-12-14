import time
import torch

# 1. Create w and b with requires_grad=True
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

# 2. Compute loss, call backward(), and print w.grad and b.grad
loss = (w * 2 + b - 10) ** 2
loss.backward()

print(f"w.grad = {w.grad}, b.grad = {b.grad}")

# 3. Show what happens if you forget to zero the gradients
loss_again = (w * 2 + b - 10) ** 2
loss_again.backward()
print(f"Without zeroing grad -> w.grad = {w.grad}, b.grad = {b.grad}")

# Reset gradients before starting the gradient descent loop
w.grad.zero_()
b.grad.zero_()

# 4. Manual gradient descent loop using autograd for 30 steps
w_gd = torch.tensor(1.0, requires_grad=True)
b_gd = torch.tensor(0.0, requires_grad=True)
lr = 0.01

for step in range(30):
    pred = w_gd * 2 + b_gd
    step_loss = (pred - 10) ** 2
    step_loss.backward()

    with torch.no_grad():
        w_gd -= lr * w_gd.grad
        b_gd -= lr * b_gd.grad

    w_gd.grad.zero_()
    b_gd.grad.zero_()

print(f"\nAfter 30 gradient descent steps -> w = {w_gd.item():.4f}, b = {b_gd.item():.4f}")

# Bonus Challenge: Time a large matrix multiplication on CPU and GPU (if available)
size = 2000
a_cpu = torch.randn(size, size)
b_cpu = torch.randn(size, size)

start_cpu = time.time()
c_cpu = torch.matmul(a_cpu, b_cpu)
cpu_time = time.time() - start_cpu
print(f"\nCPU matmul ({size}x{size}) time: {cpu_time:.4f}s")

if torch.cuda.is_available():
    a_gpu = a_cpu.to("cuda")
    b_gpu = b_cpu.to("cuda")
    torch.cuda.synchronize()

    start_gpu = time.time()
    c_gpu = torch.matmul(a_gpu, b_gpu)
    torch.cuda.synchronize()
    gpu_time = time.time() - start_gpu
    print(f"GPU matmul ({size}x{size}) time: {gpu_time:.4f}s")
else:
    print("GPU not available; ran comparison on CPU only.")