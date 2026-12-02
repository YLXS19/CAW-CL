"""Smoke test of all scripts on a small synthetic JODIE-format file (CPU, about a minute).

preprocess -> pretrain (both variants) -> select_checkpoint -> evaluate -> train_e2e.
Only checks that every stage runs and writes its outputs.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TINY = [
    "sampler.num_walks=8", "sampler.num_neighbors=4",
    "pretrain.epochs=2", "pretrain.batch_size=64", "pretrain.save_every=1",
    "lp_head.max_epochs=3", "nc_head.max_epochs=3", "eval.runs=2",
    "e2e.lp.max_epochs=1", "e2e.nc.max_epochs=1",
]


def write_synthetic_jodie(path, n=3000, users=120, items=50, feat_dim=8, seed=0):
    # users mostly interact with items of their own community; community 0 carries the labels
    rng = np.random.default_rng(seed)
    comm_u, comm_i = rng.integers(0, 3, users), rng.integers(0, 3, items)
    u = rng.integers(0, users, n)
    same = rng.random(n) < 0.8
    i = np.array([rng.choice(np.flatnonzero(comm_i == comm_u[x])) if s else rng.integers(0, items)
                  for x, s in zip(u, same)])
    ts = np.sort(rng.uniform(0, 2.6e6, n)).round()
    label = ((comm_u[u] == 0) & (rng.random(n) < 0.3)).astype(int)
    feats = rng.normal(size=(n, feat_dim)) + comm_u[u][:, None] * 0.5
    with open(path, "w") as f:
        f.write("user_id,item_id,timestamp,state_label,comma_separated_list_of_features\n")
        for row in zip(u, i, ts, label, feats):
            f.write(",".join([str(row[0]), str(row[1]), f"{row[2]:.1f}", str(row[3])] +
                             [f"{x:.4f}" for x in row[4]]) + "\n")


def run(args, cwd):
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable] + args, cwd=cwd, check=True)


def test_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "data", "raw"))
        os.makedirs(os.path.join(tmp, "configs"))
        write_synthetic_jodie(os.path.join(tmp, "data", "raw", "synthetic.csv"))
        with open(os.path.join(tmp, "configs", "synthetic.yaml"), "w") as f:
            f.write(f"_base_: {os.path.join(ROOT, 'configs', 'default.yaml')}\n"
                    "dataset: synthetic\nsampler:\n  alpha: 2.0e-6\n")
        S = lambda name: os.path.join(ROOT, "scripts", name)  # noqa: E731
        cfg = "configs/synthetic.yaml"

        run([S("preprocess.py"), "--dataset", "synthetic"], tmp)
        for variant in ("cawcl", "cawcl_context"):
            run([S("pretrain.py"), "--config", cfg, "--variant", variant, "--device", "cpu", "--set", *TINY], tmp)
            run_dir = os.path.join(tmp, "runs", "synthetic", variant)
            assert os.path.exists(os.path.join(run_dir, "epoch_002.pt"))
            run([S("select_checkpoint.py"), "--run-dir", run_dir, "--device", "cpu"], tmp)
            run([S("evaluate.py"), "--ckpt", os.path.join(run_dir, "best.pt"), "--device", "cpu"], tmp)
            with open(os.path.join(run_dir, "results_best.json")) as f:
                res = json.load(f)
            assert set(res["lp"]) == {"trans", "ind"} and len(res["nc"]["test_auc"]["runs"]) == 2
            for s in ("trans", "ind"):
                assert 0.0 <= res["lp"][s]["test_ap"]["mean"] <= 1.0
            # second call reuses the cached representations
            run([S("evaluate.py"), "--ckpt", os.path.join(run_dir, "best.pt"), "--device", "cpu", "--tasks", "nc"],
                tmp)
        for task in ("lp", "nc"):
            run([S("train_e2e.py"), "--config", cfg, "--task", task, "--device", "cpu", "--set", *TINY], tmp)
            assert os.path.exists(os.path.join(tmp, "runs", "synthetic", f"e2e_{task}", "results.json"))


if __name__ == "__main__":
    test_pipeline()
    print("pipeline ok")
