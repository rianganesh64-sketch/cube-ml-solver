#hope it works
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from ml.data_generator import generate_data
from ml.value_network import ValueNetwork
from ml.load import validation_loader, CustomDataset
import torch.optim as optim
import time
import matplotlib.pyplot as plt
import json

if torch.xpu.is_available():
    device = torch.device("xpu")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu") #using cpu right now, run a smaller batch test to estimate time and determine


model = ValueNetwork(
    input_dim=324,
    hidden_dim=1024,
    num_blocks=4,
    output_dim=1,
)
model.to(device)

optimizer = optim.AdamW(
    model.parameters(),
    lr = 1e-3,
    betas = (0.9, 0.999),
    eps = 1e-8,
    weight_decay=1e-2,)

criterion = nn.MSELoss() #mean squared error

end_epoch = 15 #tune based on what performance looks like
train_batch_size = 256
start_epoch = 1
resume_from_checkpoint = True


best_val_loss = float("inf")
checkpoint_path = "best_value_network.pt"


training_start = time.perf_counter()
train_losses = []
val_losses = []

if resume_from_checkpoint:
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    best_val_loss = ckpt.get("val_loss", float("inf"))
    start_epoch = ckpt.get("epoch", 0) + 1

    for param_group in optimizer.param_groups:
        param_group["lr"] = 3e-4 #lowering learning rate when resuming

if start_epoch > end_epoch:
    print(f"Starting at epoch {start_epoch - 1}, increase end_epoch to run more")


for epoch in range(start_epoch, end_epoch + 1):
    epoch_start = time.perf_counter()

    states_array, labels_array = generate_data(max_depth=20, num_of_each=45000, save=False)
    train_dataset = CustomDataset(states_array, labels_array)
    training_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)

    #Training Loop (90% of scrambles)
    model.train() #setting to training mode
    training_loss_sum = 0.0
    train_batches = 0

    for x_batch, y_batch in training_loader:
        x_batch = x_batch.to(device, dtype=torch.float32)
        target = y_batch.unsqueeze(-1).to(device, dtype=torch.float32)

        optimizer.zero_grad()
        pred = model(x_batch) #making a prediction
        loss = criterion(pred, target) #calculating loss with MSE
        loss.backward() #propogating error signal backward, populates .grad for every trainable parameter
        optimizer.step() #reads .grad values given from loss.backward() and adjusts weights with AdamW

        training_loss_sum += loss.item()
        train_batches += 1

    avg_loss = training_loss_sum / max(train_batches, 1)
    train_losses.append(avg_loss)

    #Validation Loop (10% of scrambles)
    model.eval() #setting to evaluation mode
    val_loss_sum = 0.0
    val_batches = 0

    with torch.no_grad():
        for x_batch, y_batch in validation_loader:
            x_batch = x_batch.to(device, dtype=torch.float32)
            target = y_batch.unsqueeze(-1).to(device, dtype=torch.float32)

            pred = model(x_batch)
            val_loss = criterion(pred, target)
            val_loss_sum += val_loss.item() #extracting value from tensor
            val_batches += 1

    avg_val_loss = val_loss_sum / max(val_batches, 1)
    val_losses.append(avg_val_loss)
    elapsed_time = time.perf_counter() - epoch_start

    #printing out results:
    print(f"Epoch: {epoch} out of {end_epoch}")
    print(f"Training MSE: {avg_loss}, turns: {avg_loss ** 0.5}")
    print(f"Validation MSE: {avg_val_loss}, turns: {avg_val_loss ** 0.5}")
    print(f"Time: {elapsed_time}")

    #Saving best checkpoint for future reference

    if best_val_loss > avg_val_loss:
        best_val_loss = avg_val_loss
        torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": avg_val_loss,
            "train_loss": avg_loss,
        },
        checkpoint_path, #saving to the path
    )
        print(f"saved best checkpoint: epoch {epoch}, validation MSE: {best_val_loss}")


#Saving both training loss and validation loss lists
with open("training_loss.json", "w") as file:
    json.dump(train_losses, file)
with open("validation_loss.json", "w") as file:
    json.dump(val_losses, file)




end = time.perf_counter()


print(f"Total Training Time: {end - training_start}")




#displaying loss
epochs = range(start_epoch, len(train_losses) + start_epoch)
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