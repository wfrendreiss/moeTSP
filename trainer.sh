#!/bin/bash

python3 train.py \
    --num_epochs=200 \
    --num_experts=3 \
    --moe_mode="last" \
    --moe_aux_weight=0.05 \
    --train_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/nearest_insertion_n=5_N=100000.txt" \
    --val_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/nearest_insertion_n=5_N=100000.txt" \
    --context_len=5 \
    --log_dir=dt_runs/tsp5_nn \
    --device=mps # MAC