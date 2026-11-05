"""Compare two checkpoints on the same TSP instances."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

from eval import DTModel, TSPEnv, TSPTrajectoryDataset, evaluate, load_model


def summarize(cost_a, cost_b, tolerance):
    """Positive differences mean model A produced a longer tour."""
    difference = cost_a.double() - cost_b.double()
    wins_a = difference < -tolerance
    wins_b = difference > tolerance
    ties = ~(wins_a | wins_b)
    return difference, wins_a, ties, wins_b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test_dataset", required=True)
    parser.add_argument("--model_a_dir", required=True)
    parser.add_argument("--model_b_dir", required=True)
    parser.add_argument("--checkpoint_a", default="best.pt")
    parser.add_argument("--checkpoint_b", default="best.pt")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch_size", type=int, default=2000)
    parser.add_argument("--tolerance", type=float, default=1e-6,
                        help="Absolute tour-length tolerance for ties")
    parser.add_argument("--csv", help="Optional per-instance results file")
    args = parser.parse_args()
    if args.batch_size < 1 or args.tolerance < 0:
        parser.error("batch_size must be positive and tolerance nonnegative")

    device = torch.device(args.device)
    env = TSPEnv(initial_node=0).to(device)
    dataset = TSPTrajectoryDataset(env, args.test_dataset)
    if len(dataset) == 0:
        parser.error("Test dataset must be nonempty")

    costs = []
    for label, directory, checkpoint in (
        ("A", args.model_a_dir, args.checkpoint_a),
        ("B", args.model_b_dir, args.checkpoint_b),
    ):
        params = OmegaConf.load(Path(directory) / "config.yaml")
        if params["context_len"] < dataset.num_nodes:
            parser.error(f"Model {label} context length is too short for the test instances")
        print(f"Model {label}: {directory}/{checkpoint} "
              f"(moe_mode={params.get('moe_mode', 'none')})")
        model = load_model(DTModel, str(Path(directory) / "ckpts"),
                           checkpoint, dataset, device, params)
        result = evaluate(model, env, dataset, batch_size=args.batch_size)
        cost = -result["reward"].double()
        if not torch.isfinite(cost).all():
            raise ValueError(f"Model {label} produced nonfinite tour lengths")
        costs.append(cost)
        print(f"  Length: {cost.mean().item():.8f} +/- "
              f"{cost.std(unbiased=False).item():.8f} (population std)")
        print(f"  Evaluation time: {result['elapsed_time']}")
        del model, result

    difference, wins_a, ties, wins_b = summarize(*costs, args.tolerance)
    print(f"Instances: {len(difference)}; tie tolerance: {args.tolerance:g}")
    for label, mask in (("A wins", wins_a), ("Ties", ties), ("B wins", wins_b)):
        print(f"{label}: {mask.sum().item()} ({100 * mask.double().mean().item():.4f}%)")
    print(f"Mean length difference (A - B): {difference.mean().item():.8f}")
    print("Negative favors A; positive favors B.")

    if args.csv:
        pd.DataFrame({
            "instance_index": range(len(difference)),
            "cost_a": costs[0].numpy(),
            "cost_b": costs[1].numpy(),
            "difference_a_minus_b": difference.numpy(),
            "winner": ["A" if a else "B" if b else "tie"
                       for a, b in zip(wins_a.tolist(), wins_b.tolist())],
        }).to_csv(args.csv, index=False)
        print(f"Per-instance results saved to {args.csv}")


if __name__ == "__main__":
    main()
