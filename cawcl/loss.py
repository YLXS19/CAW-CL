import torch
import torch.nn.functional as F


def info_nce_loss(z_i, z_j, temperature=0.2):
    """Symmetric InfoNCE with in-batch negatives.

    z_i, z_j: the two views of the same contexts, [B, D]. For each anchor the positive is the
    other view of its context and the remaining 2(B-1) views are negatives.
    """
    batch_size = z_i.shape[0]
    z_i = F.normalize(z_i, dim=1)
    z_j = F.normalize(z_j, dim=1)

    representations = torch.cat([z_i, z_j], dim=0)                                       # [2B, D]
    similarity_matrix = torch.matmul(representations, representations.T) / temperature  # [2B, 2B]

    # exclude self-similarity
    mask = torch.eye(2 * batch_size, device=z_i.device).bool()
    similarity_matrix = similarity_matrix.masked_fill(mask, -1e9)

    # positive of z_i[k] is z_j[k] and vice versa
    pos_sim = torch.sum(z_i * z_j, dim=1) / temperature                       # [B]
    log_denom_i = torch.logsumexp(similarity_matrix[:batch_size, :], dim=1)  # [B]
    log_denom_j = torch.logsumexp(similarity_matrix[batch_size:, :], dim=1)  # [B]

    loss_i = -(pos_sim - log_denom_i)
    loss_j = -(pos_sim - log_denom_j)
    return (loss_i + loss_j).mean() / 2


def covariance_regularizer(z):
    """Off-diagonal covariance penalty on unnormalised projections, z: [B, D]."""
    B, D = z.shape
    z_centered = z - z.mean(dim=0, keepdim=True)
    cov = (z_centered.T @ z_centered) / (B - 1)
    off_diag = cov - torch.diag(torch.diagonal(cov))
    return (off_diag ** 2).sum() / D
