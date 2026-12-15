import os
import numpy as np
import scipy.sparse as sp
import torch

from .graph_data import GraphData
from .registry import register_dataset
from .preprocessing import normalize_features, normalize_adj, build_masks

@register_dataset("cora")
def load_cora(root="./data_raw", normalize_feat=True,
              seed=42, split=(140, 500, 1000), symmetric=True):
    """
    读取 Planetoid 格式：cora.content / cora.cites
    返回 GraphData。
    """
    names_path  = os.path.join(root, "cora","cora.content")
    cites_path  = os.path.join(root,  "cora","cora.cites")

    # ---- 读节点特征 + 标签 ----
    idx_features, features, labels_raw = [], [], []
    with open(names_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            idx_features.append(int(parts[0]))
            features.append([float(x) for x in parts[1:-1]])
            labels_raw.append(parts[-1])

    # 节点 id 可能不连续，按排序后映射到 0..N-1
    node_ids = sorted(idx_features)
    old2new = {old: new for new, old in enumerate(node_ids)}

    features = np.array(features, dtype=np.float32)
    # 按新 id 重排特征（原文件顺序未必有序）
    order = np.argsort(idx_features)
    features = features[order]
    labels_raw = [labels_raw[i] for i in order]

    label_names = sorted(set(labels_raw))
    label_map = {name: i for i, name in enumerate(label_names)}
    labels = torch.LongTensor([label_map[l] for l in labels_raw])

    # ---- 读边，构邻接 ----
    rows, cols = [], []
    with open(cites_path, "r") as f:
        for line in f:
            a, b = line.strip().split("\t")
            a, b = old2new[int(a)], old2new[int(b)]
            rows.append(a); cols.append(b)   # 有向边按原文件存
    N = len(node_ids)
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                        shape=(N, N))

    # 对称化 + 二值化：把"引用方向"变成无向图，去掉重复边权重
    if symmetric:
        adj = adj + adj.T
    adj.data[:] = 1.0

    # ---- 转 PyG edge_index（不再做 normalize_adj）----
    edge_index = adj_to_edge_index(adj)
    
    # ---- 预处理 ----
    if normalize_feat:
        feat_tensor = normalize_features(features)
    else:
        feat_tensor = torch.FloatTensor(features)
    
    # ---- mask ----
    idx_train, idx_val, idx_test = build_masks(N, *split, seed=seed)

    return GraphData(
        features=feat_tensor,
        edge_index=edge_index,
        labels=labels,
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
        num_classes=len(label_names),
    )
