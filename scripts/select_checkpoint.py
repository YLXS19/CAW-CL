"""Select one pretraining checkpoint by transductive link-prediction validation AP.

For every <run-dir>/epoch_XXX.pt the encoder is frozen and one link-prediction head is trained.
The checkpoint with the best transductive validation AP is copied to <run-dir>/best.pt.
The test split is not used.
"""
import argparse
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from cawcl.backbone import load_checkpoint
from cawcl.config import apply_overrides
from cawcl.data import link_prediction_split, load_dataset
from cawcl.downstream import train_link_head
from cawcl.embed import extract_link_prediction
from cawcl.utils import get_device


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = p.parse_args()
    device = get_device(args.device)

    ckpts = sorted(glob.glob(os.path.join(args.run_dir, "epoch_*.pt")))
    if not ckpts:
        raise FileNotFoundError(f"no epoch_*.pt in {args.run_dir}")
    data = split = edge_feats = None
    scores = {}
    for path in ckpts:
        model, meta = load_checkpoint(path, device)
        cfg = apply_overrides(meta["config"], args.set)
        if data is None:
            data = load_dataset(cfg["data_dir"], cfg["dataset"])
            split = link_prediction_split(data.events, cfg["split"])
            edge_feats = torch.from_numpy(data.edge_feats).to(device)
        emb = extract_link_prediction(model, data, split, cfg, device, 1, edge_feats)
        res = train_link_head(emb, cfg, run=0, device=device, setting="trans")
        name = os.path.basename(path)
        scores[name] = res["val_ap"]
        print(f"{name}: transductive val AP = {res['val_ap']:.5f}", flush=True)

    best = max(scores, key=scores.get)
    shutil.copyfile(os.path.join(args.run_dir, best), os.path.join(args.run_dir, "best.pt"))
    with open(os.path.join(args.run_dir, "selection.json"), "w") as f:
        json.dump({"selected": best, "val_ap_trans": scores}, f, indent=2)
    print(f"selected {best}")


if __name__ == "__main__":
    main()
