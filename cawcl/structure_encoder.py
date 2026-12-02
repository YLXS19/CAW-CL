import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. Time encoding (32)
class Time2Vec(nn.Module):
    def __init__(self, out_dim, linear_dim=None):
        super(Time2Vec, self).__init__()
        if linear_dim is None:
            linear_dim = out_dim // 4

        self.out_dim = out_dim
        self.linear_dim = linear_dim
        self.periodic_dim = out_dim - linear_dim

        # linear terms
        self.w0 = nn.Parameter(torch.randn(1, linear_dim) * 0.02)
        self.b0 = nn.Parameter(torch.randn(1, linear_dim))

        # periodic terms
        self.wi = nn.Parameter(torch.randn(1, self.periodic_dim) * 0.02)
        self.bi = nn.Parameter(torch.empty(1, self.periodic_dim).uniform_(-3.14159, 3.14159))

        self.ln = nn.LayerNorm(out_dim)

    def forward(self, delta_t):
        # delta_t: [..., 1], log(1 + t_ref - t_e)
        t_linear = delta_t * self.w0 + self.b0
        t_periodic = torch.sin(delta_t * self.wi + self.bi)
        out = torch.cat([t_linear, t_periodic], dim=-1)
        return self.ln(out)


# 2. Edge features (172 -> 32)
class EdgeEncoder(nn.Module):
    def __init__(self, raw_edge_dim, out_dim=32, drop_rate=0.1):
        super(EdgeEncoder, self).__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(raw_edge_dim),
            nn.Linear(raw_edge_dim, out_dim),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.LayerNorm(out_dim)
        )

    def forward(self, edge_feat):
        return self.mlp(edge_feat)


# 3. Anonymous (hitting-count) encoding (4L -> 48)
class CAWNodeEncoder(nn.Module):
    def __init__(self, walk_len=4, out_dim=48, drop_rate=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(walk_len * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(drop_rate),
        )

    def forward(self, src_counts, dst_counts):
        # log-scaled counts
        src_log = torch.log1p(src_counts)
        dst_log = torch.log1p(dst_counts)

        # binary support
        src_bin = (src_counts > 0).float()
        dst_bin = (dst_counts > 0).float()

        combined = torch.cat([src_log, dst_log, src_bin, dst_bin], dim=-1)
        return self.mlp(combined)


# 4. Step position (8)
class PositionalEncoder(nn.Module):
    def __init__(self, max_walk_len=4, out_dim=8):
        super(PositionalEncoder, self).__init__()
        self.pos_emb = nn.Embedding(max_walk_len, out_dim)
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, seq_len, device):
        pos_indices = torch.arange(seq_len, device=device).unsqueeze(0)
        out = self.pos_emb(pos_indices)
        return self.ln(out)  # [1, Seq_Len, 8]


# 5. Direction (8)
class DirectionEncoder(nn.Module):
    def __init__(self, out_dim=8):
        super(DirectionEncoder, self).__init__()
        # 0: padding, 1: incoming, 2: outgoing
        self.dir_emb = nn.Embedding(3, out_dim)
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, walk_dirs):
        out = self.dir_emb(walk_dirs)
        return self.ln(out)


# ================= Encoder f =================
class WalkEncoder(nn.Module):
    def __init__(self, raw_edge_dim, max_walk_len=4, hidden_dim=128, drop_rate=0.1):
        super(WalkEncoder, self).__init__()
        self.drop_rate = drop_rate

        # token: 48 + 32 + 32 + 8 + 8 = 128
        self.caw_encoder = CAWNodeEncoder(walk_len=max_walk_len, out_dim=hidden_dim * 3 // 8, drop_rate=drop_rate)
        self.edge_encoder = EdgeEncoder(raw_edge_dim, out_dim=hidden_dim // 4, drop_rate=drop_rate)
        self.time_encoder = Time2Vec(out_dim=hidden_dim // 4)
        self.pos_encoder = PositionalEncoder(max_walk_len=max_walk_len, out_dim=hidden_dim // 16)
        self.dir_encoder = DirectionEncoder(out_dim=hidden_dim // 16)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=hidden_dim // 16,  # 8 heads x 16 dims
            dim_feedforward=hidden_dim * 2,
            dropout=drop_rate,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2, enable_nested_tensor=False)

        self.out_ln = nn.LayerNorm(hidden_dim)

    def forward(self, walk_src_counts, walk_dst_counts,
                walk_edge_feats, walk_delta_ts, walk_dirs, walk_padding_mask):
        """
        walk_src_counts:  [B*K, L-1, L]  float32
        walk_dst_counts:  [B*K, L-1, L]  float32
        walk_edge_feats:  [B*K, L-1, raw_edge_dim]
        walk_delta_ts:    [B*K, L-1]
        walk_dirs:        [B*K, L-1]     long
        walk_padding_mask:[B*K, L-1]     bool
        """
        B_K, L = walk_src_counts.shape[:2]
        device = walk_src_counts.device

        h_node = self.caw_encoder(walk_src_counts, walk_dst_counts)  # [B*K, L-1, 48]
        h_edge = self.edge_encoder(walk_edge_feats)                  # [B*K, L-1, 32]
        h_time = self.time_encoder(walk_delta_ts.unsqueeze(-1))      # [B*K, L-1, 32]
        h_pos = self.pos_encoder(L, device)                          # [1,   L-1, 8]
        h_dir = self.dir_encoder(walk_dirs)                          # [B*K, L-1, 8]

        x = torch.cat([
            h_node,
            h_edge,
            h_time,
            h_pos.expand(B_K, -1, -1),
            h_dir
        ], dim=-1)  # [B*K, L-1, 128]

        # chunk to keep B*K below the CUDA kernel launch limit
        CHUNK = 4096
        if x.shape[0] <= CHUNK:
            z_seq = self.transformer(x, src_key_padding_mask=walk_padding_mask)
        else:
            x_chunks = x.split(CHUNK, dim=0)
            mask_chunks = walk_padding_mask.split(CHUNK, dim=0)
            z_seq = torch.cat([
                self.transformer(xc, src_key_padding_mask=mc)
                for xc, mc in zip(x_chunks, mask_chunks)
            ], dim=0)

        z_seq = F.dropout(z_seq, p=self.drop_rate, training=self.training)

        # first token = most recent interaction
        return self.out_ln(z_seq[:, 0, :])  # [B*K, 128]


class WalkAggregator(nn.Module):
    def __init__(self, hidden_dim=128, num_walks=32, drop_rate=0.1):
        super(WalkAggregator, self).__init__()
        self.num_walks = num_walks
        self.hidden_dim = hidden_dim
        self.drop_rate = drop_rate

        # learnable summary token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # no positional encoding: the walks form an unordered set
        agg_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=hidden_dim // 32,
            dim_feedforward=hidden_dim * 2,
            dropout=drop_rate,
            batch_first=True,
            norm_first=True,
        )
        self.set_transformer = nn.TransformerEncoder(agg_layer, num_layers=1, enable_nested_tensor=False)

    def forward(self, walk_reprs, batch_size):
        """
        walk_reprs: [B * num_walks, 128]
        returns:    [B, 128]
        """
        x = walk_reprs.view(batch_size, self.num_walks, self.hidden_dim)

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # [B, num_walks + 1, 128]

        out = self.set_transformer(x)
        out = F.dropout(out, p=self.drop_rate, training=self.training)

        node_repr = out[:, 0, :]  # [B, 128]

        return node_repr


class StructureEncoder(nn.Module):
    def __init__(self, raw_edge_dim, max_walk_len=4, num_walks=32, hidden_dim=128, drop_rate=0.1):
        super().__init__()
        self.num_walks = num_walks

        # stage 1: each walk -> one vector
        self.walk_encoder = WalkEncoder(
            raw_edge_dim=raw_edge_dim,
            max_walk_len=max_walk_len,
            hidden_dim=hidden_dim,
            drop_rate=drop_rate,
        )

        # stage 2: set of walks -> view representation
        self.walk_aggregator = WalkAggregator(
            hidden_dim=hidden_dim,
            num_walks=num_walks,
            drop_rate=drop_rate,
        )

    def forward(self, walk_src_counts, walk_dst_counts,
                walk_edge_feats, walk_delta_ts, walk_dirs, walk_padding_mask):
        B = walk_src_counts.shape[0] // self.num_walks

        walk_reprs = self.walk_encoder(
            walk_src_counts, walk_dst_counts,
            walk_edge_feats, walk_delta_ts, walk_dirs, walk_padding_mask
        )  # [B * num_walks, 128]

        return self.walk_aggregator(walk_reprs, batch_size=B)  # [B, 128]
