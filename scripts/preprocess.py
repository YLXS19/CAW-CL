"""Convert raw JODIE csv files (Kumar et al., 2019) into the processed format used by TGN.

  data/raw/<name>.csv  ->  data/processed/ml_<name>.csv, data/processed/ml_<name>.npy

Reindexing follows TGN's preprocess_data.py for bipartite graphs: item ids are shifted after
the user ids, all node ids and event ids start at 1, and edge-feature row 0 is zero padding.
"""
import argparse
import os

import numpy as np
import pandas as pd


def preprocess(raw_csv, out_dir, name):
    # Header: user_id,item_id,timestamp,state_label,comma_separated_list_of_features
    df = pd.read_csv(raw_csv, header=None, skiprows=1)
    u = df[0].to_numpy(np.int64)
    i = df[1].to_numpy(np.int64)
    ts = df[2].to_numpy(np.float64)
    label = df[3].to_numpy(np.float64)
    feats = df.iloc[:, 4:].to_numpy(np.float32)

    if u.max() - u.min() + 1 != len(np.unique(u)) or i.max() - i.min() + 1 != len(np.unique(i)):
        raise ValueError("user / item ids are expected to be contiguous (bipartite JODIE format)")
    i = i + u.max() + 1
    u, i = u + 1, i + 1
    idx = np.arange(1, len(df) + 1)
    feats = np.vstack([np.zeros((1, feats.shape[1]), np.float32), feats])

    os.makedirs(out_dir, exist_ok=True)
    out = pd.DataFrame({"u": u, "i": i, "ts": ts, "label": label, "idx": idx})
    out.to_csv(os.path.join(out_dir, f"ml_{name}.csv"))
    np.save(os.path.join(out_dir, f"ml_{name}.npy"), feats)
    print(f"{name}: {len(out)} interactions, {len(np.unique(np.r_[u, i]))} nodes, "
          f"edge dim {feats.shape[1]}, {int(label.sum())} positive labels -> {out_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", nargs="+", default=["wikipedia", "reddit"])
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--out-dir", default="data/processed")
    args = p.parse_args()
    for name in args.dataset:
        preprocess(os.path.join(args.raw_dir, f"{name}.csv"), args.out_dir, name)


if __name__ == "__main__":
    main()
