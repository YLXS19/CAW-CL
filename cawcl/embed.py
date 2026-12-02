"""Representation extraction with a frozen encoder.

For a query at time t we set t_ref = t and encode one sampled walk set per node. Events are
processed in chronological order. For CAW-CL-Context the node states used by an event are read
before the event and its two endpoints are updated only afterwards.
"""
import os

import numpy as np
import torch

from .data import DestinationSampler
from .sampler import TemporalWalkSampler
from .utils import derive_seed

ROLE_SLOTS = 64  # query id = event index * 64 + role (0 src, 1 dst, 2.. negatives)
WALK_KEYS = ("walk_src_counts", "walk_dst_counts", "walk_edge_feats",
             "walk_delta_ts", "walk_dirs", "walk_padding_mask")
NEIGHBOR_KEYS = ("neighbor_ids", "neighbor_edge_feats", "neighbor_delta_ts", "neighbor_dirs")


def make_sampler(events, num_nodes, cfg):
    s = cfg["sampler"]
    return TemporalWalkSampler(events, num_nodes, s["alpha"], s["num_walks"], s["walk_len"], s["num_neighbors"])


def build_batch_view(sample, edge_feats, device):
    """Sampler output -> model inputs; walks are flattened to [B*K, L-1, ...]."""
    B, K, S = sample["walk_edge_idxs"].shape

    def t(key):
        return torch.from_numpy(sample[key]).to(device)

    return {
        "walk_src_counts": t("walk_src_counts").reshape(B * K, S, -1),
        "walk_dst_counts": t("walk_dst_counts").reshape(B * K, S, -1),
        "walk_edge_feats": edge_feats[t("walk_edge_idxs").reshape(B * K, S)],
        "walk_delta_ts": t("walk_delta_ts").reshape(B * K, S),
        "walk_dirs": t("walk_dirs").reshape(B * K, S),
        "walk_padding_mask": t("walk_padding_mask").reshape(B * K, S),
        "neighbor_ids": t("neighbor_ids"),
        "neighbor_edge_feats": edge_feats[t("neighbor_edge_idxs")],
        "neighbor_delta_ts": t("neighbor_delta_ts").unsqueeze(-1),
        "neighbor_dirs": t("neighbor_dirs"),
    }


@torch.no_grad()
def read_states_in_order(model, neighbor_ids, z_struct, src, dst):
    """Neighbour states seen by each query when the events of a batch are applied one by one.

    Rows are role-major (row r * m + j belongs to event j). Event j reads the states first and
    then updates its source and destination with their walk representations.
    """
    memory = model.neighbor_aggregator.node_embedding
    m = len(src)
    device = z_struct.device
    src = torch.tensor(src, device=device)
    dst = torch.tensor(dst, device=device)
    rows = torch.arange(neighbor_ids.shape[0] // m, device=device) * m
    states = torch.empty(*neighbor_ids.shape, memory.hidden_dim, device=device)
    for j in range(m):
        r = rows + j
        states[r] = memory.memory_bank[neighbor_ids[r]]
        memory.update_node_memory(src[j:j + 1], z_struct[j:j + 1])
        memory.update_node_memory(dst[j:j + 1], z_struct[m + j:m + j + 1])
    return states


@torch.no_grad()
def embed_events(model, sampler, events, edge_feats, device, batch_events, seed, negatives=None, with_dst=True):
    """Representations of the source, destination and negatives of every event.

    Returns float16 arrays "src" [n, d], "dst" [n, d] (if with_dst) and "neg" [n, R, d].
    """
    model.eval()
    n = len(events)
    R = 0 if negatives is None else negatives.shape[1]
    need_dst = with_dst or model.has_memory
    d = model.hidden_dim
    out = {"src": np.empty((n, d), np.float16)}
    if with_dst:
        out["dst"] = np.empty((n, d), np.float16)
    if R:
        out["neg"] = np.empty((n, R, d), np.float16)

    for a in range(0, n, batch_events):
        b = min(n, a + batch_events)
        m = b - a
        base = np.arange(a, b, dtype=np.int64) * ROLE_SLOTS
        nodes, qids = [events.src[a:b]], [base]
        if need_dst:
            nodes.append(events.dst[a:b])
            qids.append(base + 1)
        for r in range(R):
            nodes.append(negatives[a:b, r])
            qids.append(base + 2 + r)
        times = np.tile(events.ts[a:b], len(nodes))
        sample = sampler.sample(np.concatenate(nodes), times, seed, np.concatenate(qids))
        view = build_batch_view(sample, edge_feats, device)

        if model.has_memory:
            z_struct = model.structure_encoder(*[view[k] for k in WALK_KEYS])
            states = read_states_in_order(model, view["neighbor_ids"], z_struct, events.src[a:b], events.dst[a:b])
            h = model.fuse(z_struct, *[view[k] for k in NEIGHBOR_KEYS], neighbor_states=states)
        else:
            h = model(**view)[1]
        h = h.float().cpu().numpy().astype(np.float16)

        out["src"][a:b] = h[:m]
        if with_dst:
            out["dst"][a:b] = h[m:2 * m]
        if R:
            off = 2 * m if need_dst else m
            out["neg"][a:b] = h[off:off + R * m].reshape(R, m, d).transpose(1, 0, 2)
    return out


def extract_link_prediction(model, data, split, cfg, device, num_train_negatives, edge_feats):
    """Train events on the training graph, then validation and test events on the full graph.

    Column r of the training negatives (seed train_neg_seed + r) is used by head run r.
    Validation and test negatives use fixed seeds shared by all runs.
    """
    e = cfg["eval"]
    train_sampler = make_sampler(split.train, data.num_nodes, cfg)
    full_sampler = make_sampler(data.events, data.num_nodes, cfg)
    train_negs = np.stack([
        DestinationSampler(split.train.dst, e["train_neg_seed"] + r).sample(len(split.train))
        for r in range(num_train_negatives)
    ], axis=1)
    val_negs = DestinationSampler(data.events.dst, e["val_neg_seed"]).sample(len(split.val))[:, None]
    test_negs = DestinationSampler(data.events.dst, e["test_neg_seed"]).sample(len(split.test))[:, None]

    model.reset_memory()
    kw = dict(edge_feats=edge_feats, device=device, batch_events=e["batch_events"])
    tr = embed_events(model, train_sampler, split.train, negatives=train_negs, seed=derive_seed(e["seed"], 1), **kw)
    va = embed_events(model, full_sampler, split.val, negatives=val_negs, seed=derive_seed(e["seed"], 2), **kw)
    te = embed_events(model, full_sampler, split.test, negatives=test_negs, seed=derive_seed(e["seed"], 3), **kw)
    model.reset_memory()
    return {
        "train_src": tr["src"], "train_dst": tr["dst"], "train_neg": tr["neg"],
        "val_src": va["src"], "val_dst": va["dst"], "val_neg": va["neg"][:, 0],
        "test_src": te["src"], "test_dst": te["dst"], "test_neg": te["neg"][:, 0],
        "val_trans": split.val_trans, "val_ind": split.val_ind,
        "test_trans": split.test_trans, "test_ind": split.test_ind,
    }


def extract_node_classification(model, data, cfg, device, edge_feats):
    """Source-node representation of every event on the full graph."""
    e = cfg["eval"]
    sampler = make_sampler(data.events, data.num_nodes, cfg)
    model.reset_memory()
    out = embed_events(model, sampler, data.events, edge_feats, device, e["batch_events"],
                       seed=derive_seed(e["seed"], 4), with_dst=False)
    model.reset_memory()
    return {"src": out["src"], "label": data.events.label}


def cached(path, compute, refresh=False):
    if path and os.path.exists(path) and not refresh:
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    result = compute()
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **result)
    return result
