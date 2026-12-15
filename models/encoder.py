import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCNEncoder(nn.Module):
    """
    基于 PyG GCNConv 的多层 GCN 编码器。

    hidden_dims: 列表，决定中间隐藏层维度；总层数 = len(hidden_dims) + 1。
        例: hidden_dims=[64, 32], out_dim=16 → in → 64 → 32 → 16（3 层 GCN）
            hidden_dims=[64],     out_dim=32 → in → 64 → 32    （2 层 GCN）
            hidden_dims=[],       out_dim=32 → in → 32         （1 层 GCN）

    输入 x 应为已做 normalize_features 的特征；edge_index 为原始（或增强后）边索引，
    GCNConv 内部完成自环 + 对称归一化。
    """
    def __init__(self, in_dim, hidden_dims, out_dim, dropout=0.5, improved=False):
        super().__init__()
        if isinstance(hidden_dims, int):
            hidden_dims = [hidden_dims]          # 兼容标量
        self.dropout = dropout
        dims = [in_dim] + list(hidden_dims) + [out_dim]
        self.convs = nn.ModuleList(
            [GCNConv(dims[i], dims[i + 1], improved=improved)
             for i in range(len(dims) - 1)]
        )

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x