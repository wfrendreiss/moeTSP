#!/bin/bash

python3 eval.py \
    --eval_optimal_gap \
    --optimal_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/nearest_insertion_n=5_N=10000.txt" \
    --test_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/nearest_insertion_n=5_N=10000.txt" \
    --model_dir="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/dt_runs/tsp5_nn_261022101939" \
    --chk_pt_name=best.pt \
    --device=mps # MAC