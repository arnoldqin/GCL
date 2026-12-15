import os
import numpy as np
import scipy.sparse as sp
import torch

from .graph_data import GraphData
from .registry import register_dataset
from .preprocessing import normalize_features, build_masks, adj_to_edge_index


@register_dataset("citeseer")
def load_citeseer(root="./data_raw", normalize_feat=True,
                  seed=42, split=(120, 500, 1000), symmetric=True):
    names_path = os.path.join(root, "citeseer", "citeseer.content")
    cites_path = os.path.join(root, "citeseer", "citeseer.cites")

    idx_features, features, labels_raw = [], [], []
    with open(names_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            idx_features.append(parts[0])                     # 字符串 ID
            features.append([float(x) for x in parts[1:-1]])
            labels_raw.append(parts[-1])

    node_ids = sorted(idx_features)
    old2new = {old: new for new, old in enumerate(node_ids)}

    features = np.array(features, dtype=np.float32)
    order = np.argsort(idx_features)
    features = features[order]
    labels_raw = [labels_raw[i] for i in order]

    label_names = sorted(set(labels_raw))
    label_map = {name: i for i, name in enumerate(label_names)}
    labels = torch.LongTensor([label_map[l] for l in labels_raw])

    rows, cols = [], []
    with open(cites_path, "r") as f:
        for line in f:
            a, b = line.strip().split("\t")
            if a not in old2new or b not in old2new:          # 过滤悬空引用
                continue
            rows.append(old2new[a])
            cols.append(old2new[b])

    N = len(node_ids)
    adj = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(N, N),
    )
    if symmetric:
        adj = adj + adj.T
    adj.data[:] = 1.0

    edge_index = adj_to_edge_index(adj)

    if normalize_feat:
        feat_tensor = normalize_features(features)
    else:
        feat_tensor = torch.FloatTensor(features)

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