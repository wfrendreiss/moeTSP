import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from MoE_transformer.MoE_topk.moe import TopKMoE


class MaskedCausalAttention(nn.Module):
    def __init__(self, h_dim, max_T, n_heads, drop_p, att_mask=None, num_inputs=3):
        super().__init__()

        self.n_heads = n_heads
        self.max_T = max_T
        self.num_inputs = num_inputs

        self.q_net = nn.Linear(h_dim, h_dim)
        self.k_net = nn.Linear(h_dim, h_dim)
        self.v_net = nn.Linear(h_dim, h_dim)

        self.proj_net = nn.Linear(h_dim, h_dim)

        self.att_drop = nn.Dropout(drop_p)
        self.proj_drop = nn.Dropout(drop_p)

        if att_mask is not None:
            mask = att_mask
        else:
            ones = torch.ones((max_T, max_T))
            mask = torch.tril(ones).view(1, 1, max_T, max_T)
            # need to mask the return except for the first return entry
            # this is the default practice used by their notebook
            # for every inference, we first estimate the return value for the first return
            # then we estimate the action for at timestamp t
            # it is actually not mentioned in the paper. (ref: ret_sample_fn, single_return_token)
            # mask other ret entries (s, R, a, s, R, a)
            period = num_inputs
            ret_order = 2
            ret_masked_rows = torch.arange(period + ret_order - 1, max_T, period).long()
            # print(ret_masked_rows)
            # print(max_T, ret_masked_rows, mask.shape)
            mask[:, :, :, ret_masked_rows] = 0

        # register buffer makes sure mask does not get updated
        # during backpropagation
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape  # batch size, seq length, h_dim * n_heads

        N, D = (
            self.n_heads,
            C // self.n_heads,
        )  # N = num heads, D = attention dim

        # rearrange q, k, v as (B, N, T, D)
        q = self.q_net(x).view(B, T, N, D).transpose(1, 2)
        k = self.k_net(x).view(B, T, N, D).transpose(1, 2)
        v = self.v_net(x).view(B, T, N, D).transpose(1, 2)

        # weights (B, N, T, T)
        weights = q @ k.transpose(2, 3) / math.sqrt(D)
        # causal mask applied to weights
        weights = weights.masked_fill(self.mask[..., :T, :T] == 0, float("-inf"))
        # normalize weights, all -inf -> 0 after softmax
        normalized_weights = F.softmax(weights, dim=-1)

        # attention (B, N, T, D)
        attention = self.att_drop(normalized_weights @ v)

        # gather heads and project (B, N, T, D) -> (B, T, N*D)
        attention = attention.transpose(1, 2).contiguous().view(B, T, N * D)

        out = self.proj_drop(self.proj_net(attention))
        return out


class Block(nn.Module):
    # Updated to include MoE arguments
    def __init__(self, h_dim, max_T, n_heads, drop_p, att_mask=None, num_inputs=3, use_moe=False, num_experts=2, top_k=1, expert_hidden_dim=None):
        super().__init__()
        self.num_inputs = num_inputs
        self.use_moe = use_moe
        self.attention = MaskedCausalAttention(
            h_dim, max_T, n_heads, drop_p, att_mask=att_mask, num_inputs=num_inputs
        )
        # Updated to fit the moe stuff here
        if use_moe:
            self.mlp = TopKMoE(
                h_dim, drop_p, num_experts, top_k, expert_hidden_dim
            )
        else:
            self.mlp = nn.Sequential(
                nn.Linear(h_dim, 3 * h_dim),
                nn.GELU(),
                nn.Linear(3 * h_dim, h_dim),
                nn.Dropout(drop_p),
            )
        self.ln1 = nn.LayerNorm(h_dim)
        self.ln2 = nn.LayerNorm(h_dim)

    def forward(self, x, return_aux_loss=False):
        # Attention -> LayerNorm -> MLP -> LayerNorm
        x = x + self.attention(x)  # residual
        x = self.ln1(x)
        # Updated for Moe
        if self.use_moe:
            mlp_output, auxiliary_loss = self.mlp(x)
        else:
            mlp_output = self.mlp(x)
            auxiliary_loss = x.new_zeros((), dtype = torch.float32)
        x = x + mlp_output  # residual
        x = self.ln2(x)
        # Updated the return to include the auxiliary loss if using MoE
        return (x, auxiliary_loss) if return_aux_loss else x


class GraphAttentionLayer(nn.Module):
    def __init__(
        self,
        h_dim,
        n_heads,
        drop_p,
        batch_first=False,
    ):
        super().__init__()
        self.attention = nn.MultiheadAttention(h_dim, n_heads, batch_first=batch_first)
        self.mlp = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.GELU(),
            nn.Linear(h_dim, h_dim),
            nn.Dropout(drop_p),
        )
        self.ln1 = nn.LayerNorm(h_dim)
        self.ln2 = nn.LayerNorm(h_dim)

    def forward(self, x):
        # Attention -> LayerNorm -> MLP -> LayerNorm
        att, _ = self.attention(x, x, x)
        x = x + att  # residual
        x = self.ln1(x)
        x = x + self.mlp(x)  # residual
        x = self.ln2(x)
        return x


class DecisionTransformer(nn.Module):
    def __init__(
        self,
        node_dim,
        n_blocks,
        h_dim,
        context_len,
        n_heads,
        n_enc_layer,
        drop_p,
        max_timestep=4096,
        num_inputs=3,
        # Add the moe arguments to the DecisionTransformer constructor
        moe_mode="none",
        num_experts=2,
        top_k=1,
        expert_hidden_dim=None,
    ):
        super().__init__()
        # Validate the moe_mode argument
        if moe_mode not in ["none", "last", "all"]:
            raise ValueError("moe_mode must be one of 'none', 'last', or 'all'.")
        if n_blocks < 1:
            raise ValueError("n_blocks must be at least 1.")

        self.node_dim = node_dim
        self.h_dim = h_dim
        self.num_inputs = num_inputs
        self.moe_mode = moe_mode # Added to store the moe_mode for later use

        ### transformer blocks
        input_seq_len = num_inputs * context_len
        blocks = [
            Block(
                h_dim,
                input_seq_len,
                n_heads,
                drop_p,
                num_inputs=num_inputs,
                # Select which blocks use MoE based on the moe_mode argument
                # and pass their expert settings to the Block constructor
                use_moe = (
                    moe_mode == "all" 
                    or (moe_mode == "last" and i == n_blocks - 1)
                ),
                num_experts = num_experts,
                top_k = top_k,
                expert_hidden_dim = expert_hidden_dim,
            )
            for i in range(n_blocks)
        ]
        self.transformer = nn.ModuleList(blocks) # Store the blocks in a ModuleList to ensure they are registered as submodules

        ### projection heads (project to embedding)
        self.embed_ln = nn.LayerNorm(h_dim)
        self.embed_timestep = nn.Embedding(max_timestep, h_dim)
        self.embed_rtg = torch.nn.Linear(1, h_dim)
        self.embed_reward = torch.nn.Linear(1, h_dim)
        self.embed_nodefeature = torch.nn.Linear(node_dim, h_dim)
        self.encoder = nn.Sequential(
            *(
                [
                    GraphAttentionLayer(h_dim, n_heads, drop_p, batch_first=True)
                    for _ in range(n_enc_layer)
                ]
            )
        )

        ### prediction heads
        self.predict_rtg = torch.nn.Linear(h_dim, 1)

    def norm(x):
        return x / x.norm(p=2, dim=-1, keepdim=True)

    def indexing(self, input, dim, index):
        return torch.gather(
            input, dim, index.expand(index.size(0), index.size(1), input.size(-1))
        )

    def forward(
        self, timesteps, states, actions, returns_to_go, nodefeatures, selected_masks, 
        return_aux_loss = False # Added to allow returning auxiliary loss from MoE blocks
    ):

        B, T, _ = states.shape

        returns_to_go = returns_to_go.float()
        time_embeddings = self.embed_timestep(timesteps)
        nodefeature_embeddings = self.embed_nodefeature(nodefeatures)
        nodefeature_embeddings = self.encoder(nodefeature_embeddings)
        # input embeddings
        returns_embeddings = self.embed_rtg(returns_to_go) + time_embeddings
        state_embeddings = (
            self.indexing(nodefeature_embeddings, 1, states) + time_embeddings
        )
        action_embeddings = (
            self.indexing(nodefeature_embeddings, 1, actions) + time_embeddings
        )

        # stack rtg, states and actions and reshape sequence as
        # (s_0, r_0, a_0, s_1, r_1, a_1, ..., s_{T-1}, r_{T-1}, a_{T-1})
        h = (
            torch.stack(
                (
                    state_embeddings,
                    returns_embeddings,
                    action_embeddings,
                ),
                dim=1,
            )
            .permute(0, 2, 1, 3)
            .reshape(B, self.num_inputs * T, self.h_dim)
        )

        h = self.embed_ln(h)

        # transformer and prediction, we explicitly run the decoder blocks 
        # and average their auxiliary losses if using MoE
        auxiliary_losses = []
        for block in self.transformer:
            h, block_auxiliary_loss = block(h, return_aux_loss=True)
            if block.use_moe:
                auxiliary_losses.append(block_auxiliary_loss)
        # Averaging over MoE blocks so that the same loss weight works for last and all MoE blocks
        moe_auxiliary_loss = (
            torch.stack(auxiliary_losses).mean() 
            if auxiliary_losses 
            else h.new_zeros((), dtype=torch.float32)
        )

        h = h.reshape(B, T, self.num_inputs, self.h_dim).permute(0, 2, 1, 3)

        # get predictions
        # predict next rtg with implicit loss
        return_preds = self.predict_rtg(h[:, 0])
        # predict action given s, R
        action_heads = h[:, 1]
        action_pointers = (
            action_heads
            @ nodefeature_embeddings.transpose(1, 2)
            / math.sqrt(action_heads.size(-1))
        )
        action_masked_pointers = action_pointers.masked_fill(
            ~selected_masks, float("-inf")
        )
        action_preds = action_masked_pointers
        
        if return_aux_loss:
            return action_preds, return_preds, moe_auxiliary_loss
        # Preserve the original inference interface
        return action_preds, return_preds
