import torch
import torch.nn as nn


input_dim = 324 #54 * 6
hidden_dim = 1024 #greater hidden dimnensions allow for more complex relations, more time
num_blocks = 4 #fewer blocks is faster training, however may miss out on complex piece interactions
output_dim = 1 #single scalar value output

class ValueNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_blocks, output_dim=1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.output_dim = output_dim

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.input_layer = nn.Sequential(
            self.input_proj,
            self.layer_norm,
            nn.ReLU()
        )

        #list of blocks
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim) for i in range(num_blocks)]
        )
        self.head = nn.Linear(hidden_dim, output_dim)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(start_dim=1)
        x = self.input_layer(x)
        for blocks in self.blocks:
            x  = blocks(x)
        return self.head(x)





class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(), #rectified linear unit function
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        #add incoming tensor
        return self.act(x + self.main(x))


# Assuming ValueNetwork and ResidualBlock are already defined above
model = ValueNetwork(
    input_dim=324,
    hidden_dim=1024,
    num_blocks=4,
    output_dim=1,
)

