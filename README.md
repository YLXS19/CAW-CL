# CAW-CL: Self-Supervised Pretraining for Event-Driven Temporal Graphs via Causal Anonymous Walks

Official PyTorch implementation of **CAW-CL**, presented at the
*NeurIPS 2026 Workshop on Foundation Models for Temporal Systems: From Forecasting to World Modeling (FMTS)*.

**Zhiwei Wang, Yiran Wang** · Beijing University of Posts and Telecommunications · Queen Mary University of London

[[Paper (OpenReview)]](https://openreview.net/forum?id=bUjD64Zj1C) [[NeurIPS page]](https://neurips.cc/virtual/2026/loc/sydney/175066) [[Poster]](https://neurips.cc/media/PosterPDFs/NeurIPS%202026/175066.png)

<p align="center">
  <img src="assets/overview.png" width="820" alt="CAW-CL pretraining: two causal-walk sets are sampled independently from the same node-time context, encoded by a shared encoder and projection head, and contrasted with in-batch negatives.">
</p>

## Overview

CAW-CL is a self-supervised pretraining framework for continuous-time interaction graphs.
It needs no edge dropping or feature masking: for a node-time context (x, t_ref), it independently
samples two sets of **causal anonymous walks**, using only interactions strictly before t_ref,
and treats them as a positive pair. Each walk set is anonymized on its own with position-wise
hitting counts, so the representation does not depend on global node identities and extends to
nodes unseen during training. A shared hierarchical encoder (a walk-level Transformer followed by an
order-invariant set-level Transformer) is trained with a symmetric InfoNCE objective. After
pretraining the encoder is frozen and reused for every downstream task, each with only a lightweight
prediction head.

This repository contains:

- **CAW-CL**: the proposed method.
- **CAW-CL-Context**: a variant that fuses the walk representation with a first-order
  historical-neighbourhood representation built on learned dynamic node states.
- **CAW-E2E**: the architecture-matched baseline that trains the same encoder and heads end-to-end
  for each task, without pretraining.
- The evaluation protocol: transductive and inductive temporal link prediction and dynamic node
  classification on Wikipedia and Reddit, following TGN.

## Installation

```bash
git clone https://github.com/YLXS19/Self-Supervised-Pretraining-for-Temporal-Graphs-via-Causal-Anonymous-Walks.git
cd Self-Supervised-Pretraining-for-Temporal-Graphs-via-Causal-Anonymous-Walks
conda create -n cawcl python=3.12 -y
conda activate cawcl
# Install PyTorch for your CUDA version first, see https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## Data

We use the Wikipedia and Reddit datasets released with JODIE (Kumar et al., KDD 2019),
preprocessed in the same way as TGN (Rossi et al., 2020).

```bash
bash scripts/download_data.sh          # data/raw/{wikipedia,reddit}.csv  (~0.5 GB and ~2.4 GB)
python scripts/preprocess.py           # data/processed/ml_{wikipedia,reddit}.{csv,npy}
```

| Dataset   | Interactions | Nodes  | Edge dim. | Labeled nodes |
|-----------|-------------:|-------:|----------:|--------------:|
| Wikipedia | 157,474      | 9,227  | 172       | 217           |
| Reddit    | 672,447      | 11,000 | 172       | 366           |

The datasets are distributed by the JODIE authors, so please cite their paper when you use them.
We did not find an explicit license for the dataset files, so this repository does not
redistribute them. If you already have TGN's processed `ml_<name>.csv` / `ml_<name>.npy` files,
you can put them in `data/processed/` instead.

## Quick start

Run the whole pipeline for one dataset (pretrain both variants, select checkpoints, evaluate, and
train CAW-E2E):

```bash
bash scripts/reproduce.sh wikipedia
bash scripts/reproduce.sh reddit
```

Or run the steps one by one:

```bash
# 1. Contrastive pretraining on the training split (checkpoints every 10 epochs)
python scripts/pretrain.py --config configs/wikipedia.yaml --variant cawcl          # or cawcl_context

# 2. Pick one checkpoint by transductive link-prediction validation AP -> runs/.../best.pt
python scripts/select_checkpoint.py --run-dir runs/wikipedia/cawcl

# 3. Freeze the encoder and train task heads 10 times
#    (link prediction: transductive and inductive AP; node classification: ROC-AUC)
python scripts/evaluate.py --ckpt runs/wikipedia/cawcl/best.pt

# CAW-E2E baseline (encoder and head trained end-to-end, 10 runs from scratch)
python scripts/train_e2e.py --config configs/wikipedia.yaml --task lp     # or --task nc
```

You can override any config value from the command line, for example:

```bash
python scripts/pretrain.py --config configs/reddit.yaml --set pretrain.batch_size=512 pretrain.epochs=120
```

## Configuration

All hyperparameters are in [`configs/default.yaml`](configs/default.yaml); the dataset configs only
set the recency bias alpha.

| | Setting |
|---|---|
| Causal walks | K = 32 walks per view, L = 4 node positions; alpha = 2e-6 (Wikipedia), 1e-5 (Reddit) |
| Tokens | hitting counts 48 + edge 32 + Time2Vec(log(1 + t_ref - t_e)) 32 + position 8 + direction 8 = 128 |
| Encoder | walk Transformer 2 layers / 8 heads, set Transformer 1 layer / 4 heads, FFN 256, dropout 0.1 |
| Objective | symmetric InfoNCE, tau = 0.2, covariance penalty lambda_cov = 4e-4 |
| Pretraining | AdamW, peak lr 6e-4 (OneCycle, cosine), weight decay 1e-4, batch 1024, 240 epochs, grad clip 1.5 |
| Link-prediction head | [h_u ‖ h_v] 256 -> 128 -> 1, Adam lr 1e-4, batch 200, early stopping patience 10 |
| Node-classification head | h_u 128 -> 64 -> 32 -> 1, dropout 0.1, Adam lr 3e-4, batch 100, patience 10 |

## Results

Test performance (%, mean ± std over 10 runs), as reported in the paper.
† marks results from our pipeline; TGN-attn numbers are from Rossi et al. (2020).

**Temporal link prediction (AP)**

| Method | Wikipedia Trans. | Wikipedia Induc. | Reddit Trans. | Reddit Induc. |
|---|---|---|---|---|
| TGN-attn | 98.46 ± 0.1 | 97.81 ± 0.1 | 98.70 ± 0.1 | 97.55 ± 0.1 |
| CAW-N† | 98.76 ± 0.1 | 98.64 ± 0.1 | 99.21 ± 0.1 | 98.92 ± 0.2 |
| CAW-E2E† | 98.64 ± 0.1 | 98.22 ± 0.2 | 99.35 ± 0.1 | 98.91 ± 0.2 |
| CAW-CL-Context† | 98.34 ± 0.3 | 98.40 ± 0.5 | 99.64 ± 0.2 | 99.44 ± 0.4 |
| **CAW-CL†** | **98.91 ± 0.2** | **98.98 ± 0.3** | **99.83 ± 0.1** | **99.68 ± 0.2** |

**Dynamic node classification (ROC-AUC)**

| Method | Wikipedia | Reddit |
|---|---|---|
| TGN-attn | **87.81 ± 0.3** | 67.06 ± 0.9 |
| CAW-E2E† | 83.17 ± 0.6 | 65.58 ± 0.9 |
| CAW-CL-Context† | 85.91 ± 0.3 | 66.83 ± 0.4 |
| **CAW-CL†** | 85.79 ± 0.3 | **68.04 ± 0.2** |

The CAW-CL and CAW-CL-Context encoders are pretrained once per dataset. A single checkpoint is
selected and reused for every task, so their standard deviations reflect head training only.
CAW-E2E and CAW-N retrain the full model in every run. The full comparison with static and
continuous-time baselines is in Appendix D of the paper.

## Repository structure

```
configs/                  default.yaml + per-dataset configs
cawcl/
  sampler.py              temporal CSR, causal walk sampling, hitting counts
  structure_encoder.py    token encoders, walk Transformer, set Transformer (encoder f)
  neighbor_aggregator.py  dynamic node states and neighbourhood branch (CAW-CL-Context)
  backbone.py             CAW-CL, CAW-CL-Context, CAW-E2E, prediction heads
  loss.py                 InfoNCE and covariance penalty
  data.py                 TGN-format data, chronological / inductive splits, negative sampler
  embed.py                representation extraction with a frozen encoder
  downstream.py           prediction-head training
  e2e.py                  CAW-E2E training
scripts/                  download, preprocess, pretrain, select_checkpoint, evaluate, train_e2e
tests/                    unit tests and a smoke test on synthetic data
```

## Implementation notes

- Each node's interaction list keeps prefix sums of exp(alpha * t_e), so a walk step samples
  exactly from Eq. 3 over all earlier interactions with two binary searches.
- For CAW-CL-Context, the N = 16 historical neighbours of a view are the first hops of 16 distinct
  walks of that view, and the elapsed time in the neighbourhood branch is log(1 + t_ref - t_j), as
  in the walk branch.
- A node without earlier interactions gets empty walks; the first token is kept unmasked and its
  neighbours are padding.
- Link-prediction training queries are encoded on the training graph (without the held-out nodes);
  validation, test and node-classification queries on the full stream. Head run r uses training
  negatives drawn with seed `train_neg_seed + r`; validation and test negatives use fixed seeds.
- During extraction, CAW-CL-Context processes events one by one: an event reads the node states
  first and updates the states of its two endpoints afterwards.
- CAW-E2E uses Adam with lr 5e-4 / batch 1024 (link prediction) and lr 1e-4 / batch 512
  (node classification), 100 epochs and gradient clipping 1.5. Link prediction selects the epoch
  with the best transductive validation AP.
- CAW-N, TGN-attn and the other baselines of Appendix D are not included.

## Tests

```bash
python tests/test_components.py
python tests/test_pipeline.py
# or, with pytest installed (pip install pytest): python -m pytest tests
```

`test_components.py` checks that the hitting counts reproduce the example in Figure 1, that sampling
follows Eq. 3 and is strictly causal, the loss formulas, and the split. `test_pipeline.py` runs every
script on a small synthetic dataset on CPU in under a minute.

## Citation

```bibtex
@inproceedings{wang2026cawcl,
  title     = {Self-Supervised Pretraining for Event-Driven Temporal Graphs via Causal Anonymous Walks},
  author    = {Wang, Zhiwei and Wang, Yiran},
  booktitle = {NeurIPS 2026 Workshop on Foundation Models for Temporal Systems: From Forecasting to World Modeling},
  year      = {2026}
}
```

## Acknowledgements

The causal walk sampling rule follows [CAW-N](https://github.com/snap-stanford/CAW) (Wang et al., ICLR 2021).
The evaluation protocol and data preprocessing follow [TGN](https://github.com/twitter-research/tgn)
(Rossi et al., 2020). The datasets come from [JODIE](https://snap.stanford.edu/jodie/) (Kumar et al., KDD 2019).

## License

Released under the [MIT License](LICENSE).
