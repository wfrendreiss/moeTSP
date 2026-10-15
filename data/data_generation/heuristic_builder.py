import numpy as np
from pathlib import Path
import argparse
import heuristics
from tqdm import tqdm

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A script that accepts command line options.")
    
    parser.add_argument("--file", type=str, default=10, help="file for ")

    args = parser.parse_args()
    
    instances = args.file

    for name, alg in {
        "nearest_neighbor": heuristics.nearest_neighbor.NearestNeighbor,
    }:
        N = instances.shape[0]
        n = instances.shape[1]
        for i in tqdm(range(N)):
            pass # TODO
        