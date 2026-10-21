#!/bin/bash

python3 data/data_generation/instance_gen.py --nodes 5 --seed 1234 --samples 1000000
python3 data/data_generation/heuristic_builder.py --file "data/instances/instances_n=5_N=1000000.npy"