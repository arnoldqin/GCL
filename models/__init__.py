# models/__init__.py
from .encoder import GCNEncoder
from .projection import ProjectionHead

def build_encoder(cfg, in_dim):
    return GCNEncoder(in_dim, cfg["hidden_dim"], cfg["out_dim"],
                      dropout=cfg.get("dropout", 0.5),
                      improved=cfg.get("improved", False))

def build_projection(cfg, in_dim):
    return ProjectionHead(in_dim, cfg["hidden_dim"], cfg["out_dim"])

__all__ = ["GCNEncoder", "ProjectionHead", "build_encoder", "build_projection"]