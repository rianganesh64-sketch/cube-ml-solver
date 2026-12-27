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

all_preds = []
all_targets = []
all_depths = []

model = ValueNetwork(
    input_dim=324,
    hidden_dim=1024,
    num_blocks=4,
    output_dim=1,
).to(device)

ckpt = torch.load("recent_value_network.pt", map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

with torch.no_grad():
    start_time = time.perf_counter()
    for x_batch, y_batch in validation_loader:
        x_batch = x_batch.to(device, dtype=torch.float32)
        pred = model(x_batch).squeeze(-1).cpu()
        target = y_batch.float().cpu()

        all_preds.append(pred)
        all_targets.append(target)
        all_depths.append(y_batch.long().cpu())

    preds = torch.cat(all_preds)
    targets = torch.cat(all_targets)
    depths = torch.cat(all_depths)

    for low, high in buckets:
        mask = (depths >= low) & (depths <= high)
        n = mask.sum().item()
        if n == 0:
            continue
        b_preds = preds[mask]
        b_targets = targets[mask]
        b_mse = (b_preds - b_targets).pow(2).mean().item()
        b_turns = b_mse ** 0.5
        mean_pred = b_preds.mean().item()
        mean_label = b_targets.mean().item()
        bias = (b_preds - b_targets).mean().item()

        print(f"Depths {low:2d}--{high:2d} (n={n:5d})")
        print(f"MSE = {b_mse}, turns = {b_turns}")
        print(f"mean_pred = {mean_pred}, mean_label = {mean_label}, bias = {bias}")


print(f"Total Time: {time.perf_counter() - start_time}")