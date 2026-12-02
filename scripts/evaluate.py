"""Frozen-encoder evaluation: link prediction (transductive / inductive) and node classification.

Representations are extracted once per checkpoint and cached in <ckpt dir>/cache/. Each head is
trained `eval.runs` times with different seeds; mean and std of the test metric are reported.
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from cawcl.backbone import load_checkpoint
from cawcl.config import apply_overrides
from cawcl.data import link_prediction_split, load_dataset, node_classification_split
from cawcl.downstream import train_link_head, train_node_head
from cawcl.embed import cached, extract_link_prediction, extract_node_classification
from cawcl.utils import get_device, mean_std


def fingerprint(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def summarize(values):
    mean, std = mean_std(values)
    return {"mean": mean, "std": std, "runs": list(values)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tasks", nargs="+", choices=["lp", "nc"], default=["lp", "nc"])
    p.add_argument("--runs", type=int, default=None, help="default: eval.runs")
    p.add_argument("--device", default=None)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--refresh", action="store_true", help="recompute cached representations")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = p.parse_args()
    device = get_device(args.device)

    model, meta = load_checkpoint(args.ckpt, device)
    cfg = apply_overrides(meta["config"], args.set)
    runs = args.runs or cfg["eval"]["runs"]
    data = load_dataset(cfg["data_dir"], cfg["dataset"])
    edge_feats = torch.from_numpy(data.edge_feats).to(device)
    ckpt_dir = os.path.dirname(os.path.abspath(args.ckpt))
    cache_dir = None if args.no_cache else os.path.join(ckpt_dir, "cache", fingerprint(args.ckpt))
    print(f"{meta['variant']} epoch {meta['epoch']} on {cfg['dataset']}, {runs} runs, device {device}")
    results = {"checkpoint": args.ckpt, "variant": meta["variant"], "epoch": meta["epoch"], "runs": runs}

    if "lp" in args.tasks:
        split = link_prediction_split(data.events, cfg["split"])
        emb = cached(cache_dir and os.path.join(cache_dir, f"lp_{runs}.npz"),
                     lambda: extract_link_prediction(model, data, split, cfg, device, runs, edge_feats),
                     args.refresh)
        results["lp"] = {}
        for s in ("trans", "ind"):
            if not emb[f"val_{s}"].any():
                continue
            per_run = [train_link_head(emb, cfg, r, device, s) for r in range(runs)]
            results["lp"][s] = {k: summarize([r[k] for r in per_run]) for k in ("test_ap", "test_auc", "val_ap")}

    if "nc" in args.tasks:
        nsplit = node_classification_split(data.events, cfg["split"])
        emb = cached(cache_dir and os.path.join(cache_dir, "nc.npz"),
                     lambda: extract_node_classification(model, data, cfg, device, edge_feats),
                     args.refresh)
        per_run = [train_node_head(emb, nsplit, cfg, r, device) for r in range(runs)]
        results["nc"] = {k: summarize([r[k] for r in per_run]) for k in ("test_auc", "val_auc")}

    print("\nTest (%, mean +/- std)")
    for s, name in (("trans", "LP transductive AP"), ("ind", "LP inductive AP")):
        if s in results.get("lp", {}):
            r = results["lp"][s]["test_ap"]
            print(f"  {name:20s} {100 * r['mean']:.2f} +/- {100 * r['std']:.2f}")
    if "nc" in results:
        r = results["nc"]["test_auc"]
        print(f"  {'NC ROC-AUC':20s} {100 * r['mean']:.2f} +/- {100 * r['std']:.2f}")

    out = os.path.join(ckpt_dir, f"results_{os.path.splitext(os.path.basename(args.ckpt))[0]}.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
