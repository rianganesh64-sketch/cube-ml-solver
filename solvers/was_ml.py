#Implementation of weighted A* search as describe used in DeepCubeA
# checks multiple paths rather than the seemingly "best" path as seen in a greedy search, useful when the ValueNetwork isn't 100% accurate


import heapq
import time
import torch
from sim.cube_env import is_solved_batch, apply_all_moves_batch


NUM_MOVES = 18

def state_key(state_1d: torch.Tensor) -> bytes: #converts 1d cube state tensor into raw bytes, useful for dictionares and heapq tuples
    return state_1d.detach().cpu().numpy().tobytes()

def reconstruct_moves(parent_map: dict, end_key: bytes) -> list[int]:
    moves = []
    cur = end_key
    while cur in parent_map:
        prev_key, move_idx = parent_map[cur]
        moves.append(move_idx)
        cur = prev_key
    moves.reverse()
    return moves

def weighted_astar_solve(
    start_state: torch.Tensor,
    model: torch.nn.Module,
    weight_lambda: float = 0.3, #DeepCubeA used 0.2, which gives more accurate results but at the cost of more paths. They have superior hardware (will determine particular lambda through testing)
    max_expansions: int = 20_000,
    max_seconds: float = 15.0,
    device: str = "cpu", ) -> dict:
        start_time = time.perf_counter()
        model.eval()

        if start_state.dim() == 1: #checking if 1d tensor
            x_zero = start_state.unsqueeze(0)
        else:
            x_zero = x_zero.to(device=device, dtype=torch.float.32)

        x_zero = x_zero.to(device=device, dtype=torch.float.32)

        if is_solved_batch(x_zero)[0].item():
             return {
                  "solved": True,
                  "moves": [],
                  "num_moves": 0,
                  "expanded": 0,
                  "elapsed_sec": time.perf_counter() - start_time
             }

        start_cpu = x_zero[0].detach().cpu() #storing on cpu
        start_key = state_key(start_cpu)

        with torch.no_grad():
            h_zero  = float(model(x_zero).item())

        counter = 0
        open_heap = [(weight_lambda * 0 + h_zero, 0, counter, start_key, start_cpu)] #tuple layout: (f, g, counter, key, state_cpu)
        visited_g = {start_key: 0}
        parent_map = {}
        expanded = 0

        with torch.no_grad():
            while open_heap and expanded < max_expansions:
                  if (time.perf_counter() - start_time) > max_seconds:
                       break
                  _, g_cur, _, cur_k, cur_cpu = heapq.heappop(open_heap) #discarding uneeded parts of the tuple, heapq.heappop always picks lowest f
                  if g_cur > visited_g.get(cur_k, float("inf")): #checking this is shortest found path to current cube state
                       continue

                  expanded += 1
                  cur_batch = cur_cpu.unsqueeze(0).to(device=device, dtype=torch.float32)
                  next_states = apply_all_moves_batch(cur_batch).to(device=device, dtype=torch.float32)

                  solved_mask = is_solved_batch(next_states)
                  if solved_mask.any(): #checking if any of the 18 moves solves cube
                       win_move = int(torch.nonzero(solved_mask, as_tuple=False)[0].item())
                       moves = reconstruct_moves(parent_map, cur_k) + [win_move]
                       return {
                            "solved": True,
                            "moves": moves,
                            "num_moves": len(moves),
                            "expanded": expanded,
                            "elapsed_sec": time.perf_counter() - start_time,
                       }

                  next_h = model(next_states).squeeze(-1).cpu().tolist()
                  next_cpu = next_states.cpu()
                  new_g = g_cur + 1

                  for move_idx in range(NUM_MOVES):
                       child_cpu = next_cpu[move_idx]
                       child_k = state_key(child_cpu)
                       if new_g < visited_g.get(child_k, float("inf")):
                            visited_g[child_k] = new_g
                            parent_map[child_k] = (cur_k, move_idx)
                            f_new = weight_lambda * new_g + next_h[move_idx] #weighted astar formula
                            counter += 1
                            heapq.heappush(open_heap, (f_new, new_g, counter, child_k, child_cpu))

        return {
            "solved": False,
            "moves": [],
            "num_moves": -1,
            "expanded": expanded,
            "elapsed_sec": time.perf_counter() - start_time,
        }
                  
        