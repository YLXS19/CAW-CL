"""Data loading, chronological splits and negative sampling, following TGN (Rossi et al., 2020).

Processed files (built by scripts/preprocess.py):
  ml_<name>.csv : u, i, ts, label, idx   node ids start at 1, items are indexed after users
  ml_<name>.npy : edge features, row 0 is zero padding, row idx belongs to event idx
"""
import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Events:
    """Interaction stream sorted by time."""

    src: np.ndarray    # int64
    dst: np.ndarray    # int64
    ts: np.ndarray     # float64, original time scale
    eid: np.ndarray    # int64, row in the edge-feature matrix (0 = padding)
    label: np.ndarray  # float32, dynamic label of the source node

    def __len__(self):
        return len(self.src)

    def subset(self, mask):
        return Events(self.src[mask], self.dst[mask], self.ts[mask], self.eid[mask], self.label[mask])


@dataclass
class TemporalDataset:
    name: str
    events: Events
    edge_feats: np.ndarray  # float32 [num_events + 1, edge_dim]
    num_nodes: int          # max node id + 1


@dataclass
class LinkSplit:
    train: Events
    val: Events
    test: Events
    val_trans: np.ndarray   # bool masks over `val` / `test`
    val_ind: np.ndarray
    test_trans: np.ndarray
    test_ind: np.ndarray
    train_nodes: np.ndarray
    held_out_nodes: np.ndarray


@dataclass
class NodeSplit:
    train: np.ndarray       # bool masks over the full event stream
    val: np.ndarray
    test: np.ndarray


def load_dataset(data_dir, name):
    csv_path = os.path.join(data_dir, f"ml_{name}.csv")
    feat_path = os.path.join(data_dir, f"ml_{name}.npy")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"{csv_path} not found. Run scripts/download_data.sh and scripts/preprocess.py first."
        )
    df = pd.read_csv(csv_path)
    order = np.argsort(df["ts"].to_numpy(), kind="stable")
    df = df.iloc[order]
    events = Events(
        src=df["u"].to_numpy(np.int64),
        dst=df["i"].to_numpy(np.int64),
        ts=df["ts"].to_numpy(np.float64),
        eid=df["idx"].to_numpy(np.int64),
        label=df["label"].to_numpy(np.float32),
    )
    edge_feats = np.load(feat_path).astype(np.float32)
    num_nodes = int(max(events.src.max(), events.dst.max())) + 1
    return TemporalDataset(name, events, edge_feats, num_nodes)


def _time_cutoffs(events, cfg_split):
    val_time, test_time = np.quantile(events.ts, [cfg_split["val_quantile"], cfg_split["test_quantile"]])
    return val_time, test_time


def link_prediction_split(events, cfg_split):
    """70/15/15 chronological split.

    10% of all nodes are held out, sampled from nodes that interact after the training cutoff,
    and their training interactions are removed. Transductive val/test events have both
    endpoints in the training graph; inductive events have at least one unseen endpoint.
    """
    val_time, test_time = _time_cutoffs(events, cfg_split)
    all_nodes = np.union1d(events.src, events.dst)
    late = events.ts > val_time
    late_nodes = np.union1d(events.src[late], events.dst[late])
    rng = random.Random(cfg_split["seed"])
    n_held = int(cfg_split["new_node_ratio"] * len(all_nodes))
    held_out = np.array(sorted(rng.sample(sorted(late_nodes.tolist()), n_held)), dtype=np.int64)

    touches_held = np.isin(events.src, held_out) | np.isin(events.dst, held_out)
    train = events.subset((events.ts <= val_time) & ~touches_held)
    train_nodes = np.union1d(train.src, train.dst)

    val = events.subset((events.ts > val_time) & (events.ts <= test_time))
    test = events.subset(events.ts > test_time)

    def seen(ev):
        return np.isin(ev.src, train_nodes) & np.isin(ev.dst, train_nodes)

    val_seen, test_seen = seen(val), seen(test)
    return LinkSplit(train, val, test, val_seen, ~val_seen, test_seen, ~test_seen, train_nodes, held_out)


def node_classification_split(events, cfg_split):
    """70/15/15 chronological split over all events (transductive only)."""
    val_time, test_time = _time_cutoffs(events, cfg_split)
    return NodeSplit(
        train=events.ts <= val_time,
        val=(events.ts > val_time) & (events.ts <= test_time),
        test=events.ts > test_time,
    )


def pretraining_contexts(train):
    """One context (x, t_max(x) + 1) per training node."""
    nodes = np.concatenate([train.src, train.dst])
    times = np.concatenate([train.ts, train.ts])
    order = np.lexsort((times, nodes))
    nodes, times = nodes[order], times[order]
    last = np.r_[nodes[1:] != nodes[:-1], True]
    return nodes[last], times[last] + 1.0


class DestinationSampler:
    """Uniform negative destinations, as in TGN."""

    def __init__(self, dst, seed):
        self.dst = np.unique(dst)
        self.rng = np.random.RandomState(seed % (2 ** 32))

    def sample(self, size):
        return self.dst[self.rng.randint(0, len(self.dst), size)]
