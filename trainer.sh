#!/bin/bash

python3 train.py \
    --num_epochs=1000 \
    --num_experts=3 \
    --moe_mode="none" \
    --moe_aux_weight=0.05 \
    --train_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/train/best_heuristic_n=5_N=1000000.txt" \
    --val_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/eval/best_heuristic_n=5_N=10000.txt" \
    --context_len=5 \
    --save_iters=100\
    --log_dir=dt_runs/tsp5_nn \
    --device=mps # MAC