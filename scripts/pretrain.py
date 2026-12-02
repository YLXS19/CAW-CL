"""Contrastive pretraining of CAW-CL / CAW-CL-Context on the training split.

Each training node gives one context (x, t_max(x) + 1). For every batch two views are sampled
independently per context. Checkpoints are written every `pretrain.save_every` epochs to
<out>/epoch_XXX.pt.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.optim as optim
import yaml

from cawcl.backbone import VARIANTS, build_model, save_checkpoint
from cawcl.config import load_config
from cawcl.data import link_prediction_split, load_dataset, pretraining_contexts
from cawcl.embed import build_batch_view, make_sampler
from cawcl.loss import covariance_regularizer, info_nce_loss
from cawcl.utils import Logger, derive_seed, get_device, set_seed


def train_model(cfg, variant, out, device, seed):
    data = load_dataset(cfg["data_dir"], cfg["dataset"])
    split = link_prediction_split(data.events, cfg["split"])
    nodes, t_refs = pretraining_contexts(split.train)
    print(f"{cfg['dataset']}: {len(nodes)} contexts from {len(split.train)} training events, device {device}")

    raw_edge_dim = data.edge_feats.shape[1]
    model = build_model(variant, cfg, raw_edge_dim, data.num_nodes).to(device)
    sampler = make_sampler(split.train, data.num_nodes, cfg)
    edge_feats = torch.from_numpy(data.edge_feats).to(device)

    pt = cfg["pretrain"]
    batch_size = min(pt["batch_size"], len(nodes))
    steps_per_epoch = len(nodes) // batch_size  # shuffle + drop_last
    optimizer = optim.AdamW(model.parameters(), lr=pt["lr"], weight_decay=pt["weight_decay"])
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=pt["lr"],
        epochs=pt["epochs"],
        steps_per_epoch=steps_per_epoch,
        pct_start=0.05,
        anneal_strategy='cos',
        div_factor=10.0,
        final_div_factor=100.0,
    )
    log = Logger(out)
    rng = np.random.RandomState(seed)

    for epoch in range(1, pt["epochs"] + 1):
        model.train()
        perm = rng.permutation(len(nodes))
        total_loss = total_nce = total_cov = 0.0
        for step in range(steps_per_epoch):
            idx = perm[step * batch_size:(step + 1) * batch_size]
            x, t = nodes[idx], t_refs[idx]
            view1 = build_batch_view(sampler.sample(x, t, derive_seed(seed, epoch, step, 1)), edge_feats, device)
            view2 = build_batch_view(sampler.sample(x, t, derive_seed(seed, epoch, step, 2)), edge_feats, device)

            z_struct1, h1, z1 = model(**view1)
            z_struct2, h2, z2 = model(**view2)

            nce = info_nce_loss(z1, z2, temperature=pt["temperature"])
            cov = covariance_regularizer(z1) + covariance_regularizer(z2)
            loss = nce + pt["lambda_cov"] * cov

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=pt["grad_clip"])
            optimizer.step()
            scheduler.step()

            # node states are updated after the batch representations are computed
            model.update_memory(torch.from_numpy(x).to(device), (z_struct1 + z_struct2).detach() / 2.0)

            total_loss += loss.item()
            total_nce += nce.item()
            total_cov += cov.item()

        n = max(steps_per_epoch, 1)
        log(epoch=epoch, loss=total_loss / n, nce=total_nce / n, cov=total_cov / n, lr=scheduler.get_last_lr()[0])
        if epoch % pt["save_every"] == 0 or epoch == pt["epochs"]:
            save_checkpoint(os.path.join(out, f"epoch_{epoch:03d}.pt"), model, variant, cfg, epoch,
                            raw_edge_dim, data.num_nodes)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--variant", choices=VARIANTS, default="cawcl")
    p.add_argument("--out", default=None, help="default: runs/<dataset>/<variant>")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = p.parse_args()

    cfg = load_config(args.config, args.set)
    out = args.out or os.path.join("runs", cfg["dataset"], args.variant)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    set_seed(args.seed)
    train_model(cfg, args.variant, out, get_device(args.device), args.seed)


if __name__ == "__main__":
    main()
