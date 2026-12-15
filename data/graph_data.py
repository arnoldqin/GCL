from dataclasses import dataclass
import torch
import scipy.sparse as sp

@dataclass
class GraphData:
    features: torch.Tensor        # [N, F] float
    edge_index: torch.Tensor      # [2, E] long，COO 边索引
    labels: torch.Tensor          # [N] long
    idx_train: torch.Tensor       # [n_train] long
    idx_val: torch.Tensor         # [n_val] long
    idx_test: torch.Tensor        # [n_test] long
    num_classes: int

    @property
    def num_nodes(self):
        return self.features.shape[0]

    @property
    def num_features(self):
        return self.features.shape[1]

    @property
    def num_edges(self):
        return self.edge_index.size(1)