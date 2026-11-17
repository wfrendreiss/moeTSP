#!/bin/bash

python3 train.py \
    --num_epochs=200 \
    --num_experts=3 \
    --moe_mode="last" \
    --moe_aux_weight=0.01 \
    --train_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/train/best_heuristic_n=25_N=1000000.txt" \
    --val_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/eval/best_heuristic_n=25_N=100000.txt" \
    --context_len=25 \
    --save_iters=50\
    --log_dir=dt_runs/tsp25_nn \
    --device=mps # MAC