from configs import load_config
from data import get_dataset

cfg = load_config("configs/cora.yaml")
data = get_dataset(cfg["dataset"], root=cfg.get("data_root", "./data_raw"))


