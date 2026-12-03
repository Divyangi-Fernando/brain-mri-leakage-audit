"""Training helpers (needs torch). Same recipe in every experiment:
ResNet18 pretrained on ImageNet, 5 epochs, AdamW lr 3e-4, batch 64, random horizontal flip."""
import numpy as np
import torch
import torch.nn as nn
import torchvision


def get_device():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", dev)
    if dev == "cpu":
        print("WARNING: no GPU found. Training will be very slow.")
    return dev


def prep(x, dev):
    x = x.to(dev).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
    return (x - 0.449) / 0.226


@torch.no_grad()
def predict_proba(model, X, dev, bs=128):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.softmax(model(prep(X[i:i + bs], dev)), 1).cpu())
    return torch.cat(out).numpy()


def train_model(X, y, train_idx, seed, dev, epochs=5, bs=64, lr=3e-4,
                pretrained=True, val_idx=None, tag=""):
    """X: uint8 tensor [N,H,W]; y: long tensor [N]; train_idx: numpy index array."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 4)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(train_idx)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            x = X[b]
            if np.random.rand() < 0.5:
                x = x.flip(-1)
            loss = loss_fn(model(prep(x, dev)), y[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if val_idx is not None:
            va = (predict_proba(model, X[val_idx], dev).argmax(1) == y[val_idx].numpy()).mean()
            print(f"  {tag} epoch {ep + 1}: val acc {va:.4f}")
    return model
