"""A small, readable, token-level sparse MoE for a single device."""

import torch
import torch.nn as nn


class TopKMoE(nn.Module):
    """Route each token to k independently parameterized MLP experts.

    Input and output have shape [batch, sequence_length, h_dim]. The second
    return value is an unweighted load-balancing loss. 
    Keep model parameters in float32 and use autocast for mixed precision.
    """

    def __init__(
        self, h_dim, drop_p=0.0, num_experts=2, top_k=1, expert_hidden_dim=None
    ):
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError("Require 1 <= top_k <= num_experts.")
        # set up expert_hidden_dim to 3 * h_dim if not specified, otherwise use the provided value
        expert_hidden_dim = (
            3 * h_dim if expert_hidden_dim is None else expert_hidden_dim
        )
        if expert_hidden_dim < 1:
            raise ValueError("expert_hidden_dim must be positive.")

        self.num_experts = num_experts
        self.top_k = top_k
        # Count training selections for each expert to encourage balanced usage.
        self.register_buffer(
            "usage_counts", 
            torch.zeros(num_experts, dtype=torch.long), 
            persistent = False
        )
        # Set up router and experts. 
        # The router is a linear layer that outputs logits for each expert.
        self.router = nn.Linear(h_dim, num_experts, bias=False)
        self.experts = nn.ModuleList(
            # Create a list of experts, each being a small MLP.
            [
                nn.Sequential(
                    nn.Linear(h_dim, expert_hidden_dim),
                    nn.GELU(),
                    nn.Linear(expert_hidden_dim, h_dim),
                    nn.Dropout(drop_p),
                )
                for expert_i in range(num_experts)
            ]
        )

    def forward(self, x):
        # Prepare the input tokens for routing. 
        # Flatten the batch and sequence dimensions.
        original_shape = x.shape
        tokens = x.reshape(-1, original_shape[-1])
        if tokens.shape[0] == 0:
            raise ValueError("TopKMoE requires at least one token.")

        # Compute routing probabilities in float32, even under autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            probabilities = self.router(tokens.float()).softmax(dim=-1)
        # Take the top k experts
        gate_weights, expert_ids = probabilities.topk(self.top_k, dim=-1)

        # Send tokens to selected experts and combine their outputs. 
        # The output is in the same dtype as the input.
        output = torch.zeros_like(tokens)
        for expert_id, expert in enumerate(self.experts):
            token_ids, slots = torch.where(expert_ids == expert_id)
            if token_ids.numel() == 0:
                continue
            expert_output = expert(tokens[token_ids])
            # Retrieves each selected row's matching weight using paired row and column indices.
            # unsqueeze(-1) adds a final dimension so each weight can multiply every feature in its row.
            weights = gate_weights[token_ids, slots].unsqueeze(-1)
            contribution = expert_output.float() * weights
            output.index_add_(0, token_ids, contribution.to(output.dtype))

        # Calculate the balance loss, which encourages the router to use all experts equally. 
        counts = torch.bincount(
            expert_ids.reshape(-1), minlength=self.num_experts
        ).float() # Flattens the selected indices into one list. 
        # minlength ensures the result has an entry for every network, including unused ones.
        if self.training:
            self.usage_counts.add_(counts.detach().long())
        fractions = counts / expert_ids.numel()
        mean_probabilities = probabilities.mean(dim=0)
        auxiliary_loss = self.num_experts * (fractions * mean_probabilities).sum()

        # Restores the output's original dimensions 
        # and returns two results: the output tensor and auxiliary_loss.
        return output.reshape(original_shape), auxiliary_loss
