"""CAW-E2E baseline: every run trains the encoder and the task head from scratch (lp or nc)."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml

from cawcl.config import load_config
from cawcl.data import link_prediction_split, load_dataset, node_classification_split
from cawcl.e2e import train_e2e_link, train_e2e_node
from cawcl.utils import Logger, get_device, mean_std


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--task", choices=["lp", "nc"], required=True)
    p.add_argument("--runs", type=int, default=None, help="default: eval.runs")
    p.add_argument("--out", default=None, help="default: runs/<dataset>/e2e_<task>")
    p.add_argument("--device", default=None)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = p.parse_args()

    cfg = load_config(args.config, args.set)
    runs = args.runs or cfg["eval"]["runs"]
    out = args.out or os.path.join("runs", cfg["dataset"], f"e2e_{args.task}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    device = get_device(args.device)
    data = load_dataset(cfg["data_dir"], cfg["dataset"])
    edge_feats = torch.from_numpy(data.edge_feats).to(device)
    log = Logger(out)

    per_run = []
    for r in range(runs):
        if args.task == "lp":
            res = train_e2e_link(data, link_prediction_split(data.events, cfg["split"]), cfg, r, device,
                                 edge_feats, log)
        else:
            res = train_e2e_node(data, node_classification_split(data.events, cfg["split"]), cfg, r, device,
                                 edge_feats, log)
        print(f"run {r}: {res}", flush=True)
        per_run.append(res)

    if args.task == "lp":
        summary = {s: mean_std([r[s]["test_ap"] for r in per_run]) for s in ("trans", "ind")}
        for s, (m, sd) in summary.items():
            print(f"LP {s} AP: {100 * m:.2f} +/- {100 * sd:.2f}")
    else:
        summary = {"test_auc": mean_std([r["test_auc"] for r in per_run])}
        m, sd = summary["test_auc"]
        print(f"NC ROC-AUC: {100 * m:.2f} +/- {100 * sd:.2f}")
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump({"task": args.task, "runs": per_run, "summary": summary}, f, indent=2)


if __name__ == "__main__":
    main()
