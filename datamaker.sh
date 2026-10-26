#!/bin/bash

python3 data/data_generation/instance_gen.py --nodes 5 --seed 51 --samples 10000
python3 data/data_generation/heuristic_builder.py --file "data/instances/test/instances_n=5_N=10000.npy"