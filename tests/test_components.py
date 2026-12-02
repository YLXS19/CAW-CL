"""Unit tests: sampling, hitting counts, objective, split and state ordering.

python tests/test_components.py   (or python -m pytest tests)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from cawcl.backbone import build_model
from cawcl.data import Events, link_prediction_split, pretraining_contexts
from cawcl.embed import embed_events
from cawcl.loss import covariance_regularizer, info_nce_loss
from cawcl.sampler import TemporalWalkSampler, compute_cawn_count_vectors


def random_events(n=4000, users=80, items=40, seed=0):
    rng = np.random.default_rng(seed)
    ts = np.sort(rng.uniform(0, 1e6, n))
    return Events(rng.integers(1, users + 1, n), rng.integers(users + 1, users + items + 1, n), ts,
                  np.arange(1, n + 1), np.zeros(n, np.float32))


def test_hitting_counts_figure_1():
    # Figure 1 with v=1, a=2, b=3, c=4, d=5 and -1 for padding
    W = np.array([[1, 3, 1, 2], [1, 2, 4, -1]])
    W2 = np.array([[1, 5, 2, -1], [1, 5, 2, 4]])
    g = compute_cawn_count_vectors(W, 2, 4)
    g2 = compute_cawn_count_vectors(W2, 2, 4)
    assert g[0, 0].tolist() == [2, 0, 1, 0]    # v in W
    assert g[1, 1].tolist() == [0, 1, 0, 1]    # a in W
    assert g[0, 1].tolist() == [0, 1, 0, 0]    # b in W
    assert g[1, 3].tolist() == [0, 0, 0, 0]    # padding
    assert g2[0, 0].tolist() == [2, 0, 0, 0]   # v in W'
    assert g2[0, 1].tolist() == [0, 2, 0, 0]   # d in W'
    assert g2[0, 2].tolist() == [0, 0, 2, 0]   # a in W'


def test_recency_bias():
    ev = Events(np.array([1, 1]), np.array([2, 3]), np.array([0.0, 1000.0]), np.array([1, 2]),
                np.zeros(2, np.float32))
    alpha = 1e-3
    s = TemporalWalkSampler(ev, 4, alpha, num_walks=1, walk_len=2, num_neighbors=1)
    n = 200_000
    out = s.sample(np.ones(n, np.int64), np.full(n, 2000.0), seed=3)
    p_recent = (out["walk_edge_idxs"][:, 0, 0] == 2).mean()
    expected = np.exp(alpha * 1000) / (1 + np.exp(alpha * 1000))
    assert abs(p_recent - expected) < 0.005


def test_walks_causal_and_deterministic():
    ev = random_events()
    s = TemporalWalkSampler(ev, 122, 1e-5, num_walks=32, walk_len=4, num_neighbors=16)
    rng = np.random.default_rng(1)
    q, t = rng.integers(1, 121, 500), rng.uniform(0, 1.1e6, 500)
    a = s.sample(q, t, seed=11)
    b = s.sample(q, t, seed=11)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    # samples depend on the query id, not on the batch
    c = s.sample(q[:100], t[:100], seed=11, qids=np.arange(100))
    assert np.array_equal(a["walk_edge_idxs"][:100], c["walk_edge_idxs"])

    t_of_edge = np.r_[np.nan, ev.ts]
    te = t_of_edge[a["walk_edge_idxs"]]
    valid = a["walk_dirs"] > 0
    assert np.all(np.where(valid[..., 0], te[..., 0] < t[:, None], True))
    assert np.all(np.where(valid[..., 1:], te[..., 1:] < te[..., :-1], True))
    # neighbours are first hops of the same view
    for i in range(50):
        if a["neighbor_dirs"][i, 0] > 0:
            assert set(a["neighbor_edge_idxs"][i]) <= set(a["walk_edge_idxs"][i, :, 0])

    # no earlier interaction: empty walks with one unmasked padding token, padded neighbours
    e = s.sample(np.array([1]), np.array([-1.0]), seed=0)
    assert not e["walk_padding_mask"][0, :, 0].any() and e["walk_padding_mask"][0, :, 1:].all()
    assert (e["walk_dirs"] == 0).all() and (e["neighbor_ids"] == 0).all()


def test_info_nce_formula():
    torch.manual_seed(0)
    z1, z2, tau = torch.randn(6, 8), torch.randn(6, 8), 0.2
    z = torch.cat([torch.nn.functional.normalize(z1, dim=1), torch.nn.functional.normalize(z2, dim=1)])
    total = 0.0
    for a in range(12):
        pos = (a + 6) % 12
        denom = sum(torch.exp(z[a] @ z[b] / tau) for b in range(12) if b != a)
        total += -torch.log(torch.exp(z[a] @ z[pos] / tau) / denom)
    assert torch.allclose(info_nce_loss(z1, z2, tau), total / 12, atol=1e-5)


def test_covariance_formula():
    torch.manual_seed(0)
    z = torch.randn(10, 4)
    c = torch.cov(z.T)
    expected = sum(c[p, q] ** 2 for p in range(4) for q in range(4) if p != q) / 4
    assert torch.allclose(covariance_regularizer(z), expected, atol=1e-6)


def test_split_and_pretraining_contexts():
    ev = random_events(n=6000, users=300, items=100)
    cfg = {"val_quantile": 0.7, "test_quantile": 0.85, "new_node_ratio": 0.1, "seed": 2020}
    sp = link_prediction_split(ev, cfg)
    assert len(np.intersect1d(sp.train_nodes, sp.held_out_nodes)) == 0
    assert len(sp.held_out_nodes) == int(0.1 * len(np.union1d(ev.src, ev.dst)))
    assert sp.train.ts.max() <= sp.val.ts.min() and sp.val.ts.max() <= sp.test.ts.min()
    assert np.array_equal(sp.val_trans, ~sp.val_ind)
    nodes, t_ref = pretraining_contexts(sp.train)
    assert len(nodes) == len(np.unique(nodes)) == len(sp.train_nodes)
    for x, t in zip(nodes[:50], t_ref[:50]):
        touch = (sp.train.src == x) | (sp.train.dst == x)
        assert t == sp.train.ts[touch].max() + 1.0


def test_context_states_follow_event_order():
    # batched extraction must give the same result as processing one event at a time
    ev = random_events(n=600, users=30, items=10, seed=2)
    cfg = {"model": {"hidden_dim": 128, "dropout": 0.1}, "sampler": {"num_walks": 8, "walk_len": 4}}
    torch.manual_seed(0)
    model = build_model("cawcl_context", cfg, 8, 42)
    edge_feats = torch.randn(len(ev) + 1, 8)
    edge_feats[0] = 0
    s = TemporalWalkSampler(ev, 42, 1e-5, num_walks=8, walk_len=4, num_neighbors=4)
    negs = np.random.default_rng(0).integers(31, 41, (len(ev), 1))
    sub = ev.subset(np.arange(len(ev)) >= 400)
    outs = []
    for batch_events in (64, 1):
        model.reset_memory()
        embed_events(model, s, ev.subset(np.arange(len(ev)) < 400), edge_feats, "cpu", 64, seed=5)
        outs.append(embed_events(model, s, sub, edge_feats, "cpu", batch_events, seed=7, negatives=negs[400:]))
    for k in ("src", "dst", "neg"):
        assert np.allclose(outs[0][k].astype(np.float32), outs[1][k].astype(np.float32), atol=1e-2)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
