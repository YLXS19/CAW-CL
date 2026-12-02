"""Prediction heads on frozen representations.

Link prediction: one head per setting, early-stopped on the validation AP of that setting
(transductive or inductive). Node classification: early stopping on validation ROC-AUC.
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from .backbone import LinkPredictor, NodeClassifier
from .utils import binary_metrics, derive_seed, safe_auc, set_seed


def to_tensor(x, device):
    return torch.from_numpy(np.ascontiguousarray(x)).to(device)


@torch.no_grad()
def predict(fn, *xs, chunk=65536):
    out = [fn(*(x[a:a + chunk].float() for x in xs)).float().cpu() for a in range(0, len(xs[0]), chunk)]
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)


def link_loss(pos_logits, neg_logits):
    return (F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
            + F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits)))


def train_link_head(emb, cfg, run, device, setting, log=None):
    """setting: "trans" or "ind". Training negatives come from column `run` of emb["train_neg"]."""
    h = cfg["lp_head"]
    set_seed(derive_seed(cfg["eval"]["seed"], 100, run))
    head = LinkPredictor(emb["train_src"].shape[1]).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=h["lr"])

    tr_src, tr_dst = to_tensor(emb["train_src"], device), to_tensor(emb["train_dst"], device)
    tr_neg = to_tensor(emb["train_neg"][:, run % emb["train_neg"].shape[1]], device)
    va_m, te_m = emb[f"val_{setting}"], emb[f"test_{setting}"]
    va = [to_tensor(emb[f"val_{k}"][va_m], device) for k in ("src", "dst", "neg")]
    te = [to_tensor(emb[f"test_{k}"][te_m], device) for k in ("src", "dst", "neg")]

    def evaluate(src, dst, neg):
        return binary_metrics(predict(head, src, dst), predict(head, src, neg))

    best_ap, best_epoch, best_state, bad = -1.0, -1, None, 0
    n = len(tr_src)
    for epoch in range(h["max_epochs"]):
        head.train()
        perm = torch.randperm(n, device=device)
        total = 0.0
        for a in range(0, n, h["batch_size"]):
            i = perm[a:a + h["batch_size"]]
            u = tr_src[i].float()
            loss = link_loss(head(u, tr_dst[i].float()), head(u, tr_neg[i].float()))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(i)

        head.eval()
        val_ap, _ = evaluate(*va)
        if log:
            log(run=run, setting=setting, epoch=epoch, loss=total / n, val_ap=val_ap)
        if best_state is None or val_ap > best_ap:
            best_ap, best_epoch, best_state, bad = val_ap, epoch, copy.deepcopy(head.state_dict()), 0
        else:
            bad += 1
            if bad >= h["patience"]:
                break

    head.load_state_dict(best_state)
    head.eval()
    test_ap, test_auc = evaluate(*te)
    return {"val_ap": float(best_ap), "test_ap": float(test_ap), "test_auc": float(test_auc), "epoch": best_epoch}


def train_node_head(emb, split, cfg, run, device, log=None):
    h = cfg["nc_head"]
    set_seed(derive_seed(cfg["eval"]["seed"], 200, run))
    X = to_tensor(emb["src"], device)
    y = torch.from_numpy(emb["label"].astype(np.float32)).to(device)
    tr = torch.from_numpy(np.flatnonzero(split.train)).to(device)
    va, te = np.flatnonzero(split.val), np.flatnonzero(split.test)
    X_va, X_te = X[to_tensor(va, device)], X[to_tensor(te, device)]

    head = NodeClassifier(X.shape[1], h["dropout"]).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=h["lr"])
    best_auc, best_epoch, best_state, bad = -1.0, -1, None, 0
    for epoch in range(h["max_epochs"]):
        head.train()
        perm = tr[torch.randperm(len(tr), device=device)]
        total = 0.0
        for a in range(0, len(perm), h["batch_size"]):
            i = perm[a:a + h["batch_size"]]
            loss = F.binary_cross_entropy_with_logits(head(X[i].float()), y[i])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(i)

        head.eval()
        val_auc = safe_auc(emb["label"][va], predict(head, X_va))
        if log:
            log(run=run, epoch=epoch, loss=total / max(len(tr), 1), val_auc=val_auc)
        if best_state is None or val_auc > best_auc:
            best_auc, best_epoch, best_state, bad = val_auc, epoch, copy.deepcopy(head.state_dict()), 0
        else:
            bad += 1
            if bad >= h["patience"]:
                break

    head.load_state_dict(best_state)
    head.eval()
    test_auc = safe_auc(emb["label"][te], predict(head, X_te))
    return {"val_auc": float(best_auc), "test_auc": float(test_auc), "epoch": best_epoch}
