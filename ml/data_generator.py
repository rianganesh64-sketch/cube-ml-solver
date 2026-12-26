from sim.cube_env import scrambler
import numpy as np
import time
from pathlib import Path
#to run: cd.. followed by python -m ml.data_generator



def generate_data(max_depth, num_of_each, save=True): #paper has a uniform distribution of states, trying first, maybe worth experimenting adding more states for longer scrambles?
    states_list = []
    labels_list = []
    start_time = time.perf_counter()
    for i in range(1, max_depth + 1):
        for n in range(1, num_of_each + 1):
            scrambled_cube = scrambler(i)
            states_list.append(scrambled_cube)
            labels_list.append(i)
    elapsed_time = time.perf_counter() - start_time
    labels_array = np.array(labels_list)
    states_array = np.array(states_list)

    if save:
        out_dir = Path("ml/data")
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "labels", labels_array)
        np.save(out_dir / "states", states_array)

    print(f"generated {len(labels_array)} samples in {elapsed_time} secs")
    return states_array, labels_array




if __name__ == "__main__":
    generate_data(20, 50000)
