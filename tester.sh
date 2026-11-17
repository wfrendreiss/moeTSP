#!/bin/bash
echo "---------------Model vs All References---------------"

python3 eval.py \
    --eval_optimal_gap \
    --optimal_dataset \
        "/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/nearest_neighbor_n=25_N=100000.txt" \
        "/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/nearest_insertion_n=25_N=100000.txt" \
        "/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/farthest_insertion_n=25_N=100000.txt" \
        "/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/best_heuristic_n=25_N=100000.txt" \
        "/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/optimal_n=25_N=100000.txt" \
    --test_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/best_heuristic_n=25_N=100000.txt" \
    --model_dir="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/dt_runs/tsp25_nn_261112150353" \
    --chk_pt_name=best.pt \
    --device=mps # MAC

echo "---------------Dense vs. OPT---------------"

python3 eval.py \
    --eval_optimal_gap \
    --optimal_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/optimal_n=25_N=100000.txt" \
    --test_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/optimal_n=25_N=100000.txt" \
    --model_dir="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/dt_runs/tsp25_nn_261111145035" \
    --chk_pt_name=best.pt \
    --device=mps # MAC

echo "---------------Dense vs MoE---------------"
python3 compare_models.py \
    --test_dataset=data/outputs/test/best_heuristic_n=25_N=100000.txt \
    --model_a_dir=dt_runs/tsp25_nn_261111145035 \
    --model_b_dir=dt_runs/tsp25_nn_261112150353 \
    --device=mps
