import numpy as np
from pathlib import Path
import argparse
from contextlib import ExitStack
from heuristics.nearest_neighbor import NearestNeighbor
from heuristics.nearest_insertion import NearestInsertion
from heuristics.farthest_insertion import FarthestInsertion
from heuristics.optimal import Optimal
from tqdm import tqdm

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A script that accepts command line options.")
    
    parser.add_argument("--file", type=str, default=10, help="file for inputs")

    args = parser.parse_args()
    
    instances = np.load(args.file)
    output_dir = Path(__file__).parent.parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    N, n = instances.shape[:2]
    algorithms = {
        "nearest_neighbor": NearestNeighbor,
        "nearest_insertion": NearestInsertion,
        "farthest_insertion": FarthestInsertion,
        "optimal": Optimal
    }
    algorithms = {name: alg(n) for name, alg in algorithms.items()}

    with ExitStack() as stack:
        output_files = {
            name: stack.enter_context(
                (output_dir / f"{name}_n={n}_N={N}.txt").open("w", encoding="utf-8")
            )
            for name in (*algorithms, "best_heuristic")
        }
        for locs in tqdm(instances, total=N):
            best_length = float("inf")
            best_string = None
            for name, algorithm in algorithms.items():
                algorithm.set_locations(locs)
                tour = algorithm.build_tour()
                mystring = algorithm.write_output(tour)
                output_files[name].write(mystring.rstrip() + "\n")
                ordered_locs = locs[np.asarray(tour)]
                tour_length = np.linalg.norm(
                    ordered_locs - np.roll(ordered_locs, -1, axis=0), axis=1
                ).sum()
                if (tour_length < best_length) and (name != "Optimal"): # do not want to train on the MILP optimal!
                    best_length = tour_length
                    best_string = mystring
            output_files["best_heuristic"].write(best_string.rstrip() + "\n")

