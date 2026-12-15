import os
import numpy as np
import scipy.sparse as sp
import torch

from .graph_data import GraphData
from .registry import register_dataset
from .preprocessing import normalize_features, normalize_adj, build_masks

@register_dataset("citeseer")
def load_citeseer(root="./data_raw", normalize_feat=True,
              seed=42, split=(120, 500, 1000)):
    """
    读取 Planetoid 格式：citeseer.content / citeseer.cites
    返回 GraphData。
    """
    names_path  = os.path.join(root, "citeseer","citeseer.content")
    cites_path  = os.path.join(root, "citeseer","citeseer.cites")

    # ---- 读节点特征 + 标签 ----
    idx_features, features, labels_raw = [], [], []
    with open(names_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            idx_features.append(parts[0])
            features.append([float(x) for x in parts[1:-1]])
            labels_raw.append(parts[-1])

    # 节点 id 可能不连续，按排序后映射到 0..N-1
    node_ids = sorted(idx_features)
    old2new = {old: new for new, old in enumerate(node_ids)}

    order = np.argsort(idx_features)
    features = np.array(features, dtype=np.float32)[order]
    labels_raw = [labels_raw[i] for i in order]

    label_names = sorted(set(labels_raw))
    label_map = {name: i for i, name in enumerate(label_names)}
    labels = torch.LongTensor([label_map[l] for l in labels_raw])

    # ---- 读边，构邻接 ----
    rows, cols = [], []
    with open(cites_path, "r") as f:
        for line in f:
            a, b = line.strip().split("\t")
            if a not in old2new or b not in old2new:          # ← Citeseer 有引用指向不存在的节点
                continue
            a, b = old2new[a], old2new[b]
            rows.append(a); cols.append(b)   # 有向边按原文件存
    N = len(node_ids)
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                        shape=(N, N))

    # ---- 预处理 ----
    if normalize_feat:
        feat_tensor = normalize_features(features)
    else:
        feat_tensor = torch.FloatTensor(features)
    adj = normalize_adj(adj)

    # ---- mask ----
    idx_train, idx_val, idx_test = build_masks(N, *split, seed=seed)

    return GraphData(
        features=feat_tensor,
        adj=adj,
        labels=labels,
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
        num_classes=len(label_names),
    )
