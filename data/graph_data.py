from dataclasses import dataclass
import torch
import scipy.sparse as sp

@dataclass
class GraphData:
    features: torch.Tensor        # [N, F] float
    adj: sp.csr_matrix            # [N, N] 稀疏邻接（训练时可按需转 torch.sparse）
    labels: torch.Tensor          # [N] long
    idx_train: torch.Tensor       # [n_train] long
    idx_val: torch.Tensor         # [n_val] long
    idx_test: torch.Tensor        # [n_test] long
    num_classes: int

    @property
    def num_nodes(self):
        return self.features.shape[0]

    @property：
    def num_features(self):
        return self.features.shape[1]
