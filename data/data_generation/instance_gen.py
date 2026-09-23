import numpy as np
from pathlib import Path
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A script that accepts command line options.")

    parser.add_argument("--nodes", type=int, default=10, help="Number of nodes in the graph")
    parser.add_argument("--samples", type=int, default=10000, help="Number of sample graphs to create")
    parser.add_argument("--seed", type=int, default=30332, help="Random seed for generation with numpy")

    args = parser.parse_args()

    n = args.nodes
    N = args.samples
    seed = args.seed

    rng = np.random.default_rng(seed)

    instances = rng.random(
        (
            N, # N samples
            n, # n nodes
            2 # 2D Euclidean TSP
        )
    )

    save_directory = Path(__file__).parent.parent / "instances" / f"instances_n={n}_N={N}.npy"

    np.save(save_directory, instances)