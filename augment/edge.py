import torch


def drop_edges(edge_index: torch.Tensor, drop_rate: float) -> torch.Tensor:
    """
    随机丢弃 edge_index 中的边。

    edge_index: [2, E] LongTensor（PyG 标准格式）
    drop_rate: 每条边被丢弃的概率
    返回: [2, E'] 的过滤后边索引（不修改原 tensor）
    """
    if drop_rate <= 0:
        return edge_index
    E = edge_index.size(1)
    keep = torch.rand(E, device=edge_index.device) > drop_rate   # True=保留
    return edge_index[:, keep]


def drop_edges_symmetric(edge_index: torch.Tensor, drop_rate: float) -> torch.Tensor:
    """按无向边（i<j）去重后整体删，保证正反两条边同时保留/丢弃。"""
    if drop_rate <= 0:
        return edge_index
    src, dst = edge_index[0], edge_index[1]
    # 只取 i<j 的一半，作为"无向边"代表
    mask_upper = src < dst
    src_u = src[mask_upper].cpu()
    dst_u = dst[mask_upper].cpu()
    E_u = src_u.numel()
    keep_u = torch.rand(E_u) > drop_rate

    src_keep = src_u[keep_u]
    dst_keep = dst_u[keep_u]
    # 展开成双向
    new_src = torch.cat([src_keep, dst_keep]).to(edge_index.device)
    new_dst = torch.cat([dst_keep, src_keep]).to(edge_index.device)
    return torch.stack([new_src, new_dst], dim=0)