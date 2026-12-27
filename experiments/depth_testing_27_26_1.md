# 12/27/2026

## Comparing Bellman estimates to scramble depth

### Reasoning:
Ran one epoch using bellman modifications. Error stayed increased significantly. Depth testing revealed that the new ValueNetwork saw decreased error on lower depths, by skyrocketed on higher depths. This test compares the bellman estimates (updated cost-to-go), and scramble depth (crude proxy of cost-to-go used for evaluation).

### Raw Resuts:

```
Depths  1-- 5 (n=24923)
MSE = 0.06551206111907959, turns = 0.25595324010271797
mean_pred = 3.0632848739624023, mean_label = 2.9892868995666504, bias = 0.07399789243936539
Depths  6--10 (n=25127)
MSE = 1.45680570602417, turns = 1.2069820653283005
mean_pred = 8.118224143981934, mean_label = 8.012019157409668, bias = 0.10620500892400742
Depths 11--15 (n=24986)
MSE = 7.792482376098633, turns = 2.7915018137372996
mean_pred = 10.702678680419922, mean_label = 13.017970085144043, bias = -2.315290689468384
Depths 16--20 (n=24964)
MSE = 43.19550323486328, turns = 6.572328600645534
mean_pred = 11.62183666229248, mean_label = 17.991548538208008, bias = -6.369710922241211
Total Time: 10.198309546000019
```




**Run config:**
- Test on 100k validation set
- Using best ValueNetwork from last experiment, most recent target_model for bellman
- Scramble Buckets: 1-5, 6-10, 11-15, 16-20

**Notes:**
Bias is close to zero for lower depths, bellman estimates in line with scramble depth. Is significantly negative for for depths 11-15, and even more so for depths 16-20. This is due to move canceling on longer scrambles and perhaps a not fully trained bellman. Plan is more training and tracking bias.

### Testing Code:

```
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

ckpt = torch.load("best_value_network.pt", map_location=device)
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
```
