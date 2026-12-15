from .edge import drop_edges
from .feature import mask_features


def build_augmentation(cfg):
    """
    根据 config 返回一个增强函数：
        augment(features, edge_index) -> ((feat1, ei1), (feat2, ei2))
    """
    edge_drop_rate = cfg.get("edge_drop_rate", 0.2)
    feat_mask_rate = cfg.get("feat_mask_rate", 0.2)

    def augment(features: torch.Tensor, edge_index: torch.Tensor):
        feat1 = mask_features(features, feat_mask_rate)
        ei1 = drop_edges(edge_index, edge_drop_rate)
        feat2 = mask_features(features, feat_mask_rate)
        ei2 = drop_edges(edge_index, edge_drop_rate)
        return (feat1, ei1), (feat2, ei2)

    return augment


__all__ = ["drop_edges", "mask_features", "build_augmentation"]
