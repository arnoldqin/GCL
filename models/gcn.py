import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    """单层 GCN：H' = A_norm @ (H W)"""
    def __init__(self, in_dim, out_dim, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, x, adj):
        x = self.linear(x)
        return torch.sparse.mm(adj, x)   # 稀疏矩阵乘，adj 是 COO sparse