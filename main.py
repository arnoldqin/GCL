import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import load_config
from data import get_dataset
from models import build_encoder, build_projection
from augment import build_augmentation
from losses import info_nce_loss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def linear_eval(encoder, features, edge_index, labels,
                idx_train, idx_test, num_classes, device, epochs=200):
    encoder.eval()
    with torch.no_grad():
        h = encoder(features, edge_index).detach()

    linear = nn.Linear(h.size(1), num_classes).to(device)
    opt = torch.optim.Adam(linear.parameters(), lr=0.01, weight_decay=1e-4)

    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(linear(h)[idx_train], labels[idx_train])
        loss.backward()
        opt.step()

    with torch.no_grad():
        acc = (linear(h)[idx_test].argmax(1) == labels[idx_test]).float().mean().item()
    return acc


def main():
    cfg = load_config("configs/citeseer.yaml")
    set_seed(cfg["train"]["seed"])

    data = get_dataset(
        cfg["dataset"],
        root=cfg.get("data_root", "./data_raw"),
        normalize_feat=cfg.get("normalize_feat", True),
        split=tuple(cfg["split"]),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    features = data.features.to(device)
    edge_index = data.edge_index.to(device)      # ← 直接用，无需再转换
    labels = data.labels.to(device)
    idx_train = data.idx_train.to(device)
    idx_test = data.idx_test.to(device)

    encoder = build_encoder(cfg["model"], in_dim=data.num_features).to(device)
    projection = build_projection(cfg["projection"], in_dim=cfg["model"]["out_dim"]).to(device)
    augment = build_augmentation(cfg["augment"])

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(projection.parameters()),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    epochs = cfg["train"]["epochs"]
    log_interval = cfg["train"].get("log_interval", 10)

    for epoch in range(epochs):
        encoder.train()
        projection.train()
        optimizer.zero_grad()

        (feat1, ei1), (feat2, ei2) = augment(features, edge_index)

        h1 = encoder(feat1, ei1)
        h2 = encoder(feat2, ei2)
        z1 = projection(h1)
        z2 = projection(h2)

        loss = info_nce_loss(z1, z2, temperature=cfg["loss"]["temperature"])
        loss.backward()
        optimizer.step()

        if epoch % log_interval == 0 or epoch == epochs - 1:
            print(f"[Epoch {epoch:03d}] loss={loss.item():.4f}")

    acc = linear_eval(
        encoder, features, edge_index, labels,
        idx_train, idx_test, data.num_classes,
        device, epochs=cfg["train"].get("eval_epochs", 200),
    )
    print(f"[Linear Eval] test acc = {acc:.4f}")


if __name__ == "__main__":
    main()