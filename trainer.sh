#!/bin/bash

python3 train.py \
    --num_epochs=100 \
    --train_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/nearest_neighbor_n=5_N=1000000.txt" \
    --val_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/nearest_neighbor_n=5_N=1000000.txt" \
    --context_len=5 \
    --log_dir=dt_runs/tsp5_nn \
    --device=mps # MAC