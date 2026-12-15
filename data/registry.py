DATASET_REGISTRY = {}

def register_dataset(name):
    """装饰器：把加载函数注册到全局表里"""
    def wrapper(fn):
        if name in DATASET_REGISTRY:
            raise ValueError(f"dataset '{name}' already registered")
        DATASET_REGISTRY[name] = fn
        return fn
    return wrapper

def get_dataset(name, root="./data_raw", **kwargs):
    """
    统一入口。main.py 只调这个。
    kwargs 透传给具体 loader（如 normalize、seed 等）。
    """
    if name not in DATASET_REGISTRY:
        raise KeyError(
            f"未知数据集 '{name}'，已注册: {list(DATASET_REGISTRY)}"
        )
    return DATASET_REGISTRY[name](root=root, **kwargs)
