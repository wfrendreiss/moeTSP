#!/bin/bash

python3 eval.py \
    --eval_optimal_gap \
    --optimal_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/nearest_neighbor_n=7_N=50000.txt" \
    --test_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/nearest_neighbor_n=7_N=50000.txt" \
    --model_dir="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/dt_runs/tsp5_nn_261021124710" \
    --chk_pt_name=best.pt \
    --device=mps # MAC