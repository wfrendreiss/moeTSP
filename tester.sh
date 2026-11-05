#!/bin/bash
echo "---------------Nearest Neighbor---------------"

python3 eval.py \
    --eval_optimal_gap \
    --optimal_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/nearest_neighbor_n=5_N=10000.txt" \
    --test_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/best_heuristic_n=5_N=10000.txt" \
    --model_dir="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/dt_runs/tsp5_nn_261028145641" \
    --chk_pt_name=best.pt \
    --device=mps # MAC

echo "---------------Nearest Insertion---------------"

python3 eval.py \
    --eval_optimal_gap \
    --optimal_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/nearest_insertion_n=5_N=10000.txt" \
    --test_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/best_heuristic_n=5_N=10000.txt" \
    --model_dir="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/dt_runs/tsp5_nn_261028145641" \
    --chk_pt_name=best.pt \
    --device=mps # MAC

echo "---------------Farthest Insertion---------------"

python3 eval.py \
    --eval_optimal_gap \
    --optimal_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/farthest_insertion_n=5_N=10000.txt" \
    --test_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/best_heuristic_n=5_N=10000.txt" \
    --model_dir="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/dt_runs/tsp5_nn_261028145641" \
    --chk_pt_name=best.pt \
    --device=mps # MAC

echo "---------------Best Heuristic---------------"

python3 eval.py \
    --eval_optimal_gap \
    --optimal_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/best_heuristic_n=5_N=10000.txt" \
    --test_dataset="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/data/outputs/test/best_heuristic_n=5_N=10000.txt" \
    --model_dir="/Users/wfrendreiss/Documents/Documents - William’s Mac mini/CS7643/project/dt_runs/tsp5_nn_261028145641" \
    --chk_pt_name=best.pt \
    --device=mps # MAC

echo "---------------Dense vs MoE---------------"
python3 compare_models.py \
    --test_dataset=data/outputs/test/best_heuristic_n=5_N=10000.txt \
    --model_a_dir=dt_runs/tsp5_nn_261028145641 \
    --model_b_dir=dt_runs/tsp5_nn_261026144537 \
    --device=mps
