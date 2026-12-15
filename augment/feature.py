import torch


def mask_features(features: torch.Tensor, mask_rate: float) -> torch.Tensor:
    """
    随机把特征的一部分维度置 0（每个元素独立，逐元素 mask）。

    等价于 GRACE 的 "feature masking"：对每个节点的特征向量，
    以 mask_rate 概率把某个维度置 0。

    features: [N, F]
    返回: 同 shape 的新 tensor（不修改原 tensor）
    """
    if mask_rate <= 0:
        return features
    mask = (torch.rand_like(features) > mask_rate).float()   # 1=保留, 0=置零
    return features * mask
