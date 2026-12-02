"""CAW-E2E: the CAW-CL encoder and head trained end-to-end for one task, without pretraining.

Every run initialises the full model from scratch. Walks are re-sampled for each training batch;
validation and test use the same fixed sampling and negative seeds as the frozen-encoder
evaluation. Link prediction selects the epoch with the best transductive validation AP,
node classification the epoch with the best validation ROC-AUC.
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from .backbone import CAWE2E, model_kwargs
from .data import DestinationSampler
from .downstream import link_loss, predict
from .embed import build_batch_view, embed_events, make_sampler
from .utils import binary_metrics, derive_seed, safe_auc, set_seed


def _step(model, optimizer, loss, clip):
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
    optimizer.step()


def train_e2e_link(data, split, cfg, run, device, edge_feats, log=None):
    t, e = cfg["e2e"]["lp"], cfg["eval"]
    set_seed(derive_seed(e["seed"], 300, run))
    model = CAWE2E(data.edge_feats.shape[1], "lp", **model_kwargs(cfg)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"])
    train_sampler = make_sampler(split.train, data.num_nodes, cfg)
    full_sampler = make_sampler(data.events, data.num_nodes, cfg)
    neg_sampler = DestinationSampler(split.train.dst, e["train_neg_seed"] + run)
    val_negs = DestinationSampler(data.events.dst, e["val_neg_seed"]).sample(len(split.val))[:, None]
    test_negs = DestinationSampler(data.events.dst, e["test_neg_seed"]).sample(len(split.test))[:, None]
    kw = dict(edge_feats=edge_feats, device=device, batch_events=e["batch_events"])

    def scores(events, negs, seed):
        emb = embed_events(model, full_sampler, events, negatives=negs, seed=seed, **kw)
        src, dst, neg = (torch.from_numpy(x).to(device) for x in (emb["src"], emb["dst"], emb["neg"][:, 0]))
        return predict(model.head, src, dst), predict(model.head, src, neg)

    def metrics(pos, neg, masks):
        return {s: binary_metrics(pos[m], neg[m]) if m.any() else (float("nan"), float("nan"))
                for s, m in masks.items()}

    rng = np.random.RandomState(derive_seed(run, 301))
    tr = split.train
    best_ap, best_epoch, best_state, bad = -1.0, -1, None, 0
    for epoch in range(t["max_epochs"]):
        model.train()
        perm = rng.permutation(len(tr))
        total = 0.0
        for step, a in enumerate(range(0, len(tr), t["batch_size"])):
            i = perm[a:a + t["batch_size"]]
            m = len(i)
            nodes = np.concatenate([tr.src[i], tr.dst[i], neg_sampler.sample(m)])
            sample = train_sampler.sample(nodes, np.tile(tr.ts[i], 3), derive_seed(run, epoch, step))
            h = model(**build_batch_view(sample, edge_feats, device))[0]
            loss = link_loss(model.head(h[:m], h[m:2 * m]), model.head(h[:m], h[2 * m:]))
            _step(model, optimizer, loss, t["grad_clip"])
            total += loss.item() * m

        val = metrics(*scores(split.val, val_negs, derive_seed(e["seed"], 2)),
                      {"trans": split.val_trans, "ind": split.val_ind})
        if log:
            log(run=run, epoch=epoch, loss=total / len(tr), val_ap_trans=val["trans"][0], val_ap_ind=val["ind"][0])
        if best_state is None or val["trans"][0] > best_ap:
            best_ap, best_epoch, best_state, bad = val["trans"][0], epoch, copy.deepcopy(model.state_dict()), 0
            best_val = val
        else:
            bad += 1
            if bad >= t["patience"]:
                break

    model.load_state_dict(best_state)
    test = metrics(*scores(split.test, test_negs, derive_seed(e["seed"], 3)),
                   {"trans": split.test_trans, "ind": split.test_ind})
    return {s: {"val_ap": float(best_val[s][0]), "test_ap": float(test[s][0]), "test_auc": float(test[s][1]),
                "epoch": best_epoch} for s in ("trans", "ind")}


def train_e2e_node(data, nsplit, cfg, run, device, edge_feats, log=None):
    t, e = cfg["e2e"]["nc"], cfg["eval"]
    set_seed(derive_seed(e["seed"], 400, run))
    model = CAWE2E(data.edge_feats.shape[1], "nc", **model_kwargs(cfg)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"])
    sampler = make_sampler(data.events, data.num_nodes, cfg)
    ev = data.events
    labels = torch.from_numpy(ev.label.astype(np.float32)).to(device)
    tr_idx = np.flatnonzero(nsplit.train)
    va_ev, te_ev = ev.subset(nsplit.val), ev.subset(nsplit.test)
    kw = dict(edge_feats=edge_feats, device=device, batch_events=e["batch_events"], with_dst=False)

    def auc(events, seed):
        emb = embed_events(model, sampler, events, seed=seed, **kw)
        return safe_auc(events.label, predict(model.head, torch.from_numpy(emb["src"]).to(device)))

    rng = np.random.RandomState(derive_seed(run, 401))
    best_auc, best_epoch, best_state, bad = -1.0, -1, None, 0
    for epoch in range(t["max_epochs"]):
        model.train()
        perm = tr_idx[rng.permutation(len(tr_idx))]
        total = 0.0
        for step, a in enumerate(range(0, len(perm), t["batch_size"])):
            i = perm[a:a + t["batch_size"]]
            sample = sampler.sample(ev.src[i], ev.ts[i], derive_seed(run, epoch, step, 7))
            h = model(**build_batch_view(sample, edge_feats, device))[0]
            loss = F.binary_cross_entropy_with_logits(model.head(h), labels[torch.from_numpy(i).to(device)])
            _step(model, optimizer, loss, t["grad_clip"])
            total += loss.item() * len(i)

        val_auc = auc(va_ev, derive_seed(e["seed"], 5))
        if log:
            log(run=run, epoch=epoch, loss=total / max(len(tr_idx), 1), val_auc=val_auc)
        if best_state is None or val_auc > best_auc:
            best_auc, best_epoch, best_state, bad = val_auc, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= t["patience"]:
                break

    model.load_state_dict(best_state)
    return {"val_auc": float(best_auc), "test_auc": float(auc(te_ev, derive_seed(e["seed"], 6))),
            "epoch": best_epoch}
