import torch
import torch.nn as nn
from .structure_encoder import StructureEncoder
from .neighbor_aggregator import NeighborAggregator

VARIANTS = ("cawcl", "cawcl_context")


def projection_head(hidden_dim):
    # pi: Linear - LN - GELU - Linear
    return nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
    )


class CAWCL(nn.Module):
    """Causal-walk encoder f + projection head. Downstream tasks use h = f(W)."""

    has_memory = False

    def __init__(self, raw_edge_dim, hidden_dim=128, num_walks=32, max_walk_len=4, drop_rate=0.1):
        super(CAWCL, self).__init__()
        self.hidden_dim = hidden_dim
        self.structure_encoder = StructureEncoder(
            raw_edge_dim=raw_edge_dim,
            max_walk_len=max_walk_len,
            num_walks=num_walks,
            hidden_dim=hidden_dim,
            drop_rate=drop_rate,
        )
        self.projector = projection_head(hidden_dim)

    def forward(self,
                walk_src_counts, walk_dst_counts,
                walk_edge_feats, walk_delta_ts, walk_dirs, walk_padding_mask,
                **neighbor_inputs):
        h = self.structure_encoder(
            walk_src_counts, walk_dst_counts,
            walk_edge_feats, walk_delta_ts, walk_dirs, walk_padding_mask
        )  # [B, 128]
        z = self.projector(h)
        # (h_walk, h, z); here h_walk == h
        return h, h, z

    def update_memory(self, node_ids, h_walk):
        pass

    def reset_memory(self):
        pass


class CAWCLContext(nn.Module):
    """CAW-CL with a first-order historical-neighbourhood branch on dynamic node states."""

    has_memory = True

    def __init__(self, max_nodes, raw_edge_dim, hidden_dim=128, num_walks=32, max_walk_len=4, drop_rate=0.1):
        super(CAWCLContext, self).__init__()
        self.hidden_dim = hidden_dim

        self.structure_encoder = StructureEncoder(
            raw_edge_dim=raw_edge_dim,
            max_walk_len=max_walk_len,
            num_walks=num_walks,
            hidden_dim=hidden_dim,
            drop_rate=drop_rate,
        )

        self.neighbor_aggregator = NeighborAggregator(
            max_nodes=max_nodes,
            raw_edge_dim=raw_edge_dim,
            hidden_dim=hidden_dim,
            drop_rate=drop_rate,
        )

        # phi_fuse
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

        self.projector = projection_head(hidden_dim)

    def fuse(self, z_struct, neighbor_ids, neighbor_edge_feats, neighbor_delta_ts, neighbor_dirs,
             neighbor_states=None):
        z_inherent = self.neighbor_aggregator(
            neighbor_ids, neighbor_edge_feats, neighbor_delta_ts, neighbor_dirs, neighbor_states
        )
        z_combined = torch.cat([z_struct, z_inherent], dim=-1)  # [B, 256]
        return self.fusion_layer(z_combined)                    # [B, 128]

    def forward(self,
                walk_src_counts, walk_dst_counts,
                walk_edge_feats, walk_delta_ts, walk_dirs, walk_padding_mask,
                neighbor_ids, neighbor_edge_feats, neighbor_delta_ts, neighbor_dirs):
        z_struct = self.structure_encoder(
            walk_src_counts, walk_dst_counts,
            walk_edge_feats, walk_delta_ts, walk_dirs, walk_padding_mask
        )
        h = self.fuse(z_struct, neighbor_ids, neighbor_edge_feats, neighbor_delta_ts, neighbor_dirs)
        z = self.projector(h)
        return z_struct, h, z

    def update_memory(self, node_ids, h_walk):
        self.neighbor_aggregator.update_momentum_memory(node_ids, h_walk)

    def reset_memory(self):
        self.neighbor_aggregator.node_embedding.reset()


# ================= Prediction heads =================
class LinkPredictor(nn.Module):
    # [h_u || h_v]: 256 -> 128 -> 1
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h_src, h_dst):
        return self.mlp(torch.cat([h_src, h_dst], dim=-1)).squeeze(-1)


class NodeClassifier(nn.Module):
    # h_u: 128 -> 64 -> 32 -> 1
    def __init__(self, hidden_dim=128, drop_rate=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(drop_rate),
            nn.Linear(hidden_dim // 2, hidden_dim // 4), nn.ReLU(), nn.Dropout(drop_rate),
            nn.Linear(hidden_dim // 4, 1),
        )

    def forward(self, h):
        return self.mlp(h).squeeze(-1)


class CAWE2E(nn.Module):
    """Same encoder and head as CAW-CL, trained end-to-end for one task without pretraining."""

    has_memory = False

    def __init__(self, raw_edge_dim, task, hidden_dim=128, num_walks=32, max_walk_len=4, drop_rate=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.structure_encoder = StructureEncoder(
            raw_edge_dim=raw_edge_dim,
            max_walk_len=max_walk_len,
            num_walks=num_walks,
            hidden_dim=hidden_dim,
            drop_rate=drop_rate,
        )
        if task == "lp":
            self.head = LinkPredictor(hidden_dim)
        elif task == "nc":
            self.head = NodeClassifier(hidden_dim)
        else:
            raise ValueError(f"unknown task {task}")

    def forward(self,
                walk_src_counts, walk_dst_counts,
                walk_edge_feats, walk_delta_ts, walk_dirs, walk_padding_mask,
                **neighbor_inputs):
        h = self.structure_encoder(
            walk_src_counts, walk_dst_counts,
            walk_edge_feats, walk_delta_ts, walk_dirs, walk_padding_mask
        )
        return h, h, h

    def update_memory(self, node_ids, h_walk):
        pass

    def reset_memory(self):
        pass


# ================= Build / checkpoint =================
def model_kwargs(cfg):
    return dict(
        hidden_dim=cfg["model"]["hidden_dim"],
        num_walks=cfg["sampler"]["num_walks"],
        max_walk_len=cfg["sampler"]["walk_len"],
        drop_rate=cfg["model"]["dropout"],
    )


def build_model(variant, cfg, raw_edge_dim, num_nodes):
    if variant == "cawcl":
        return CAWCL(raw_edge_dim, **model_kwargs(cfg))
    if variant == "cawcl_context":
        return CAWCLContext(num_nodes, raw_edge_dim, **model_kwargs(cfg))
    raise ValueError(f"variant must be one of {VARIANTS}")


def save_checkpoint(path, model, variant, cfg, epoch, raw_edge_dim, num_nodes):
    torch.save({
        "variant": variant,
        "epoch": epoch,
        "config": cfg,
        "raw_edge_dim": raw_edge_dim,
        "num_nodes": num_nodes,
        "model_state_dict": model.state_dict(),
    }, path)


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["variant"], ckpt["config"], ckpt["raw_edge_dim"], ckpt["num_nodes"])
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device), ckpt
