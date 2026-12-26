import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import random
from pathlib import Path



#remeber, spend first 900,000 shuffled scrambes for training, and the remain 100,000 exclusively for validation (to prevent overfitting) and have proper verification
#indices = range(1_000_000)
master_pool = list(range(1_000_000))
random.Random(42).shuffle(master_pool) #adding a seed for more consistent testing
training_set = master_pool[0:900_000]
validation_set = master_pool[900_000:]

states_path = 'ml/data/states.npy'
labels_path = 'ml/data/labels.npy'

class CustomDataset(Dataset):
    def __init__(self, states, labels, indices=None):
        if isinstance(states, (str, Path)):
            self.states = np.load(states, mmap_mode="r")
        else:
            self.states = states

        if isinstance(labels, (str, Path)):
            self.labels = np.load(labels, mmap_mode="r")
        else:
            self.labels = labels

        if len(self.states) != len(self.labels):
            raise ValueError(f"Lists are not the same length. states: {len(self.states)}, labels: {len(self.labels)}")

        if indices is not None:
            self.indices = indices
        else:
            self.indices = range(len(self.states))

    def __len__(self):
        return len(self.indices) #length of active index subset

    def __getitem__(self, index):
        global_index = self.indices[index]
        state = self.states[global_index]
        label = self.labels[global_index]

        state_tensor = torch.tensor(state, dtype=torch.long)
        state_one_hot = F.one_hot(state_tensor, num_classes=6).to(torch.float32) #this can be later optimized by coverting it in bulk instead of for each scramble
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return state_one_hot, label_tensor


# training_data_set = CustomDataset(states_path, labels_path, indices=training_set)
# training_loader = DataLoader(training_data_set, batch_size=256, shuffle=True)

validation_data_set = CustomDataset(states_path, labels_path, indices=validation_set)
validation_loader = DataLoader(validation_data_set, batch_size=256, shuffle=False)




