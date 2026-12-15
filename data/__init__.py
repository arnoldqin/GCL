# 先 import 具体数据集，触发 @register_dataset 装饰器执行
from .cora import load_cora          # 新增数据集就加一行，例如 from .citeseer import load_citeseer
from .citeseer import load_citeseer

# 再导出统一入口
from .registry import get_dataset, DATASET_REGISTRY
from .graph_data import GraphData

__all__ = ["get_dataset", "GraphData"]