import os
import yaml

def load_config(path):
    """读取 YAML 配置，返回 dict。"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        cfg = {}
    return cfg

__all__ = ["load_config"]
