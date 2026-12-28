import random
import torch
from sim.cube_env import apply_all_moves_batch, is_solved_batch
from solvers.was_ml import weighted_astar_solve
from ml.value_network import ValueNetwork

device = "cuda" if torch.cuda.is_available() else "cpu"


def make_solved_state(device: str = "cpu") -> torch.Tensor:
    """Return a 324-dim one-hot tensor (54 stickers x 6 colors) for a solved cube."""
    colors = torch.arange(6).repeat_interleave(9)
    return torch.nn.functional.one_hot(colors, num_classes=6).float().reshape(-1).to(device)

model = ValueNetwork(
    input_dim=324,
    hidden_dim=1024,
    num_blocks=4,
    output_dim=1,
).to(device)

ckpt = torch.load("best_value_network.pt", map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

def quick_scramble(depth: int):
    state = make_solved_state(device)
    moves = []
    last_face = None
    for _ in range(depth):
        choices = [m for m in range(18) if (m // 3) != last_face]
        m = random.choice(choices)
        moves.append(m)
        last_face = m // 3
        state = apply_all_moves_batch(state.unsqueeze(0))[m]
    return state, moves

for d in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]:
    s, scramble_moves = quick_scramble(d)
    out = weighted_astar_solve(
        start_state=s,
        model=model,
        weight_lambda=0.3,
        max_expansions=20_000,
        max_seconds=15,
        device=device,
    )
    print(
        f"depth={d} | solved={out['solved']} | sol_len={out['num_moves']} | "
        f"expanded={out['expanded']} | t={out['elapsed_sec']*1000:.1f}ms"
    )


import torch


