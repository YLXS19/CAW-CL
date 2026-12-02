import torch
import torch.nn as nn
import torch.nn.functional as F
from .structure_encoder import Time2Vec, EdgeEncoder, DirectionEncoder


class DynamicMomentumEmbedding(nn.Module):
    """Dynamic node states m_x, initialised to zero and updated with momentum beta_x."""

    def __init__(self, max_nodes, hidden_dim, drop_rate=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mem_drop_rate = drop_rate * 0.5

        self.register_buffer('memory_bank', torch.zeros(max_nodes, hidden_dim))
        # number of previous updates n_x of each node
        self.register_buffer('update_counts', torch.zeros(max_nodes, dtype=torch.long))

    def forward(self, node_ids):
        mem = self.memory_bank[node_ids].detach()
        return F.dropout(mem, p=self.mem_drop_rate, training=self.training)

    def reset(self):
        self.memory_bank.zero_()
        self.update_counts.zero_()

    @torch.no_grad()
    def get_dynamic_momentum(self, counts):
        # beta = 0 for the first update (n_x = 0), 0.4 afterwards
        momentum = torch.zeros_like(counts, dtype=torch.float)
        momentum[counts >= 1] = 0.4
        return momentum.unsqueeze(-1)

    @torch.no_grad()
    def update_node_memory(self, node_ids, h_walk):
        """m_x <- beta_x * m_x + (1 - beta_x) * stopgrad(h_x); node_ids must be unique."""
        counts = self.update_counts[node_ids]
        current_momentum = self.get_dynamic_momentum(counts)

        old_mem = self.memory_bank[node_ids]
        new_mem = current_momentum * old_mem + (1.0 - current_momentum) * h_walk.detach()

        self.memory_bank[node_ids] = new_mem
        self.update_counts[node_ids] += 1


class NeighborAggregator(nn.Module):
    def __init__(self, max_nodes, raw_edge_dim, hidden_dim=128, drop_rate=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.drop_rate = drop_rate

        edge_dim = hidden_dim // 4
        time_dim = hidden_dim // 4
        dir_dim = hidden_dim // 8

        self.node_embedding = DynamicMomentumEmbedding(max_nodes, hidden_dim, drop_rate=drop_rate)  # 128
        self.edge_encoder = EdgeEncoder(raw_edge_dim, out_dim=edge_dim, drop_rate=drop_rate)       # 32
        self.time_encoder = Time2Vec(out_dim=time_dim)                                            # 32
        self.dir_encoder = DirectionEncoder(out_dim=dir_dim)                                      # 16

        # 128 + 32 + 32 + 16 = 208
        fusion_in_dim = hidden_dim + edge_dim + time_dim + dir_dim

        # learned decay lambda_r, one per modality
        self.decay_node = nn.Parameter(torch.tensor([0.1]))
        self.decay_edge = nn.Parameter(torch.tensor([0.1]))
        self.decay_time = nn.Parameter(torch.tensor([0.0]))
        self.decay_dir = nn.Parameter(torch.tensor([0.0]))

        # phi_msg
        self.message_fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(drop_rate)
        )

        agg_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=hidden_dim // 32,
            dim_feedforward=hidden_dim * 2,
            dropout=drop_rate,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(agg_layer, num_layers=1, enable_nested_tensor=False)

    def forward(self, neighbor_ids, neighbor_edge_feats, neighbor_delta_ts, neighbor_dirs, neighbor_states=None):
        """
        neighbor_ids:        [B, N]
        neighbor_edge_feats: [B, N, raw_edge_dim]
        neighbor_delta_ts:   [B, N, 1]   log(1 + t_ref - t_j)
        neighbor_dirs:       [B, N]
        neighbor_states:     [B, N, 128] optional, states read outside (downstream extraction)
        """
        if neighbor_states is None:
            h_neighbors = self.node_embedding(neighbor_ids)   # [B, N, 128]
        else:
            h_neighbors = neighbor_states
        e_neighbors = self.edge_encoder(neighbor_edge_feats)  # [B, N, 32]
        t_neighbors = self.time_encoder(neighbor_delta_ts)    # [B, N, 32]
        d_neighbors = self.dir_encoder(neighbor_dirs)         # [B, N, 16]

        # rho_r(dt) = exp(-ReLU(lambda_r) * dt)
        h_neighbors = h_neighbors * torch.exp(-F.relu(self.decay_node) * neighbor_delta_ts)
        e_neighbors = e_neighbors * torch.exp(-F.relu(self.decay_edge) * neighbor_delta_ts)
        t_neighbors = t_neighbors * torch.exp(-F.relu(self.decay_time) * neighbor_delta_ts)
        d_neighbors = d_neighbors * torch.exp(-F.relu(self.decay_dir) * neighbor_delta_ts)

        raw_messages = torch.cat([h_neighbors, e_neighbors, t_neighbors, d_neighbors], dim=-1)  # [B, N, 208]

        m_neighbors = self.message_fusion(raw_messages)  # [B, N, 128]
        m_neighbors = F.dropout(m_neighbors, p=self.drop_rate, training=self.training)

        out = self.transformer(m_neighbors)

        return out.mean(dim=1)  # [B, 128]

    def update_momentum_memory(self, node_ids, h_walk):
        self.node_embedding.update_node_memory(node_ids, h_walk)
