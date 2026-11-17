#!/bin/bash

# python3 data/data_generation/instance_gen.py --nodes 25 --seed 251 --samples 1000000 # train
# python3 data/data_generation/instance_gen.py --nodes 25 --seed 252 --samples 100000 # test
# python3 data/data_generation/instance_gen.py --nodes 25 --seed 253 --samples 100000 # eval
# python3 data/data_generation/heuristic_builder.py --file "data/instances/train/instances_n=25_N=1000000.npy"
# python3 data/data_generation/heuristic_builder.py --file "data/instances/eval/instances_n=25_N=100000.npy"
python3 data/data_generation/heuristic_builder.py --file "data/instances/test/instances_n=25_N=100000.npy"