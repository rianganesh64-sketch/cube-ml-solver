import json
import time
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from ml.data_generator import generate_data
from ml.load import CustomDataset, validation_loader
from ml.value_network import ValueNetwork
import copy
from sim.cube_env import apply_all_moves_batch, is_solved_batch


if torch.xpu.is_available():
    device = torch.device("xpu")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


model = ValueNetwork(
    input_dim=324,
    hidden_dim=1024,
    num_blocks=4,
    output_dim=1,
).to(device)


#Implementing Bellman to assess neighbors
target_model = copy.deepcopy(model).to(device)
target_model.eval()

def sync_target_network(live_model, target_net):
    target_net.load_state_dict(live_model.state_dict())
    target_net.eval()


optimizer = optim.AdamW(
    model.parameters(),
    lr=1e-3,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=1e-2,
)
torch.xpu.is_available()

criterion = nn.HuberLoss(delta=1.5)


end_epoch = 61
train_batch_size = 256
start_epoch = 1
resume_from_checkpoint = True


best_val_loss = float("inf")
best_checkpoint_path = "best_value_network.pt"
recent_checkpoint_path = "recent_value_network.pt"


if resume_from_checkpoint:
    ckpt = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    start_epoch = ckpt.get("epoch", 0) + 1
    # Reset when switching from prior MSE scale to Huber loss scale
    best_val_loss = float("inf")


    for param_group in optimizer.param_groups:
        param_group["lr"] = 3e-4


if start_epoch > end_epoch:
    print(f"Starting at epoch {start_epoch}, increase end_epoch to run more")

sync_target_network(model, target_model)


training_start = time.perf_counter()
train_losses = []
val_losses = []


for epoch in range(start_epoch, end_epoch + 1):

    epoch_start = time.perf_counter()

    states_array, labels_array = generate_data(max_depth=20, num_of_each=45000, save=False)
    train_dataset = CustomDataset(states_array, labels_array)
    training_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)


    # Training Loop
    model.train()
    train_huber_sum = 0.0
    train_sq_err_sum = 0.0
    train_samples = 0
    batch_count = 0
    NUM_MOVES = 18

    for x_batch, y_batch in training_loader:
        x_batch = x_batch.to(device, dtype=torch.float32)
        target = y_batch.unsqueeze(-1).to(device, dtype=torch.float32)

        with torch.no_grad():
            next_x = apply_all_moves_batch(x_batch).to(device, dtype=torch.float32)
            next_vals = target_model(next_x).squeeze(-1)

            solved_mask = is_solved_batch(next_x).to(device)
            next_vals = torch.where(solved_mask, torch.zeros_like(next_vals), next_vals)

            min_next_val, _ = next_vals.view(x_batch.size(0), NUM_MOVES).min(dim=1, keepdim=True)
            bellman_target = 1.0 + min_next_val

        model.train()
        optimizer.zero_grad()
        pred = model(x_batch)
        loss = criterion(pred, bellman_target)
        loss.backward()
        optimizer.step()

        batch_n = target.size(0)
        train_huber_sum += loss.item() * batch_n
        train_sq_err_sum += (pred.detach() - bellman_target).pow(2).sum().item()
        train_samples += batch_n
        batch_count += 1

        if (batch_count % 250 == 0):
            sync_target_network(model, target_model)


        


    avg_train_huber = train_huber_sum / max(train_samples, 1)
    avg_train_mse = train_sq_err_sum / max(train_samples, 1)
    train_turns = avg_train_mse ** 0.5


    # Validation Loop
    model.eval()
    val_huber_sum = 0.0
    val_sq_err_sum = 0.0
    val_samples = 0
    val_bias_sum = 0.0


    with torch.no_grad():
        for x_batch, y_batch in validation_loader:
            x_batch = x_batch.to(device, dtype=torch.float32)
            target = y_batch.unsqueeze(-1).to(device, dtype=torch.float32)
            target = y_batch.unsqueeze(-1).to(device, dtype=torch.float32)


            pred = model(x_batch)
            val_loss = criterion(pred, target)


            batch_n = target.size(0)
            val_huber_sum += val_loss.item() * batch_n
            val_sq_err_sum += (pred - target).pow(2).sum().item()
            val_bias_sum += (pred - target).sum().item()
            val_samples += batch_n


    avg_val_huber = val_huber_sum / max(val_samples, 1)
    avg_val_mse = val_sq_err_sum / max(val_samples, 1)
    average_val_bias = val_bias_sum / max(val_samples, 1)
    val_turns = avg_val_mse ** 0.5


    train_losses.append(avg_train_mse)
    val_losses.append(avg_val_mse)


    elapsed_time = time.perf_counter() - epoch_start
    print(f"Epoch: {epoch} out of {end_epoch}")
    print(f"Training MSE: {avg_train_mse}, turns: {train_turns}, huber: {avg_train_huber}")
    print(f"Validation MSE: {avg_val_mse}, turns: {val_turns}, huber: {avg_val_huber}")
    print(f"Bias: {average_val_bias}")
    print(f"Time: {elapsed_time}")


    if best_val_loss > avg_val_huber:
        best_val_loss = avg_val_huber
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "target_model_state_dict": target_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": avg_val_huber,
                "val_mse": avg_val_mse,
                "train_loss": avg_train_huber,
                "train_mse": avg_train_mse,
            },
            best_checkpoint_path,
        )
        print(f"saved best checkpoint: epoch {epoch}, validation huber: {best_val_loss}")
    else:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "target_model_state_dict": target_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": avg_val_huber,
                "val_mse": avg_val_mse,
                "train_loss": avg_train_huber,
                "train_mse": avg_train_mse,
            },
            recent_checkpoint_path,
        )
        print(f"saved most recent checkpoint: epoch {epoch}, validation huber: {avg_val_huber}")
        


with open("training_loss.json", "w") as file:
    json.dump(train_losses, file)
with open("validation_loss.json", "w") as file:
    json.dump(val_losses, file)


end = time.perf_counter()
print(f"Total Training Time: {end - training_start}")


epochs = range(start_epoch, start_epoch + len(train_losses))
plt.figure(figsize=(8, 4.5))
plt.plot(epochs, train_losses, marker="o", label="Training MSE")
plt.plot(epochs, val_losses, marker="s", label="Validation MSE")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("ValueNetwork Loss Curve")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("loss_curve.png", dpi=150)



