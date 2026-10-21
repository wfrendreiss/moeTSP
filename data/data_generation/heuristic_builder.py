import numpy as np
from pathlib import Path
import argparse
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

    for name, alg in {
        "nearest_neighbor": NearestNeighbor,
        "nearest_insertion": NearestInsertion,
        "farthest_insertion": FarthestInsertion,
        # "optimal": Optimal
    }.items():
        N = instances.shape[0]
        n = instances.shape[1]
        algorithm = alg(n)

        with (output_dir / f"{name}_n={n}_N={N}.txt").open("w", encoding="utf-8") as output_file:
            for i in tqdm(range(N)):
                algorithm.set_locations(instances[i])
                tour = algorithm.build_tour()
                mystring = algorithm.write_output(tour)
                output_file.write(mystring.rstrip() + "\n")

