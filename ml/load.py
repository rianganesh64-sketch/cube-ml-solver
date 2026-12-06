import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import random


#remeber, spend first 900,000,000 shuffled scrambes for training, and the remain 100,000 exclusively for validation (to prevent overfitting) and have proper verification
indices = range(1_000_000)
master_pool = list(range(1_000_000))
random.shuffle(master_pool)
training_set = master_pool[0:900_000]
validation_set = master_pool[900_000:]

states_path = 'ml/data/states.npy'
labels_path = 'ml/data/labels.npy'

class CustomDataset(Dataset):
    def __init__(self, states_path, labels_path, indices=None):
        self.states = np.load(states_path, mmap_mode="r")
        self.labels = np.load(labels_path, mmap_mode="r")
        if len(self.states) != len(self.labels):
            raise ValueError(f"Lists are not the same length. states: {self.states.len()}, labels: {self.labels.len()}")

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

        return state, label


training_data_set = CustomDataset(states_path, labels_path, indices=training_set)
training_loader = DataLoader(training_data_set, batch_size=256, shuffle=True)

validation_data_set = CustomDataset(states_path, labels_path, indices=validation_set)
validation_loader = DataLoader(validation_data_set, batch_size=256, shuffle=False)
