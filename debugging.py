#A useful file for any sort of debugging or testing

import torch
from ml.load import validation_loader
from ml.value_network import ValueNetwork
import time

device = torch.device("cpu")

buckets = [(1, 5), (6, 10), (11, 15), (16, 20)]
buckets_sq_err = {b: 0.0 for b in buckets}
bucket_counts = {b: 0 for b in buckets}

val_sq_err_sum = 0.0
val_samples = 0

model = ValueNetwork(
    input_dim=324,
    hidden_dim=1024,
    num_blocks=4,
    output_dim=1,
).to(device)

ckpt = torch.load("best_value_network.pt", map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

with torch.no_grad():
    start_time = time.perf_counter()
    for x_batch, y_batch in validation_loader:
        x_batch = x_batch.to(device, dtype=torch.float32)
        target = y_batch.unsqueeze(-1).to(device, dtype=torch.float32)

        pred = model(x_batch)
        sq_err = (pred - target).pow(2).squeeze(-1)

        val_sq_err_sum += sq_err.sum().item()
        val_samples += target.size(0)

        depths = y_batch.to(x_batch.device)
        for low, high in buckets:
            mask = (depths >= low) & (depths <= high)
            if mask.any():
                buckets_sq_err[(low, high)] += sq_err[mask].sum().item()
                bucket_counts[(low, high)] += int(mask.sum().item())

overall_mse = val_sq_err_sum / max(val_samples, 1)
print(f"Overall Val MSE: {overall_mse}, turns: {overall_mse ** 0.5}")

for low, high in buckets:
    n = bucket_counts[(low, high)]
    if n > 0:
        b_mse = buckets_sq_err[(low, high)] / n
        print(f"Depths {low:2d}--{high:2d} (n={n}): MSE = {b_mse}, turns={b_mse **0.5}")

print(f"Total Time: {time.perf_counter() - start_time}")