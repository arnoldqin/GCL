import numpy as np
import scipy.sparse as sp
import torch

def normalize_features(features: np.ndarray) -> torch.Tensor:
    """按行 L2 归一化（GRACE/GraphCL 常用）"""
    row_sum = np.linalg.norm(features, axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return torch.FloatTensor(features / row_sum)

def normalize_adj(adj: sp.csr_matrix) -> sp.csr_matrix:
    """对称归一化 D^-1/2 (A+I) D^-1/2"""
    adj = adj + sp.eye(adj.shape[0], dtype=adj.dtype, format="csr")
    deg = np.asarray(adj.sum(1)).flatten()
    d_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
    D = sp.diags(d_inv_sqrt)
    return (D @ adj @ D).tocsr()

def build_masks(num_nodes, num_train, num_val, num_test, seed=42):
    """随机划分 transductive mask（或按需换成官方 split）"""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_nodes)
    idx_train = torch.LongTensor(perm[:num_train])
    idx_val   = torch.LongTensor(perm[num_train:num_train + num_val])
    idx_test  = torch.LongTensor(perm[num_train + num_val:
                                     num_train + num_val + num_test])
    return idx_train, idx_val, idx_test

def adj_to_edge_index(adj: sp.spmatrix) -> torch.Tensor:
    """scipy sparse 邻接 → PyG 的 edge_index [2, E]（LongTensor）。"""
    coo = adj.tocoo()
    row = torch.from_numpy(coo.row.astype("int64"))
    col = torch.from_numpy(coo.col.astype("int64"))
    return torch.stack([row, col], dim=0)