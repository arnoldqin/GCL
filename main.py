from configs import load_config
from data import get_dataset

cfg = load_config("configs/citeseer.yaml")
data = get_dataset(cfg["dataset"], root=cfg.get("data_root", "./data_raw"))

print(data)