# 12/26/2026

## Testing value network on different depth scrambles to investigate learning struggles

### Summary Table:


| Depth Range | Sample Count (n) | Validation MSE | Turns |
| :--- | :--- | :--- | :--- |
| 1–5 | 24,923 | 0.0878 | 0.2963 |
| 6–10 | 25,127 | 6.4141 | 2.5326 |
| 11–15 | 24,986 | 6.8207 | 2.6116 |
| 16–20 | 24,964 | 9.5155 | 3.0847 |
| **Overall** | **100,000** | **5.7132** | **2.3902** |




**Run config:**
- Test on 100k validation set
- Using best ValueNetwork from last experiment
- Scramble Buckets: 1-5, 6-10, 11-15, 16-20

**Notes:**
Value network is highly accurate for depths 1-5 ( ≈0.3 turns error) but dramatically raises in 6-10 ( ≈2.5 turns error). 16-20 moves drags down ( ≈3.1 turns error). Likely due to use of scramble depth as a proxy for cost-to-go, planning to change to mirror DeepCubeA.


**Raw Output:**
```
Overall Val MSE: 5.713209014892578, turns: 2.39023200022353
Depths  1-- 5 (n=24923): MSE = 0.0877850459830956, turns=0.29628541304474576
Depths  6--10 (n=25127): MSE = 6.414079934625462, turns=2.5326033907079615
Depths 11--15 (n=24986): MSE = 6.82067340706401, turns=2.6116418987035743
Depths 16--20 (n=24964): MSE = 9.515506436935203, turns=3.084721452082052
Total Time: 9.778698263000024
```
### Testing Code:

```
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
```
