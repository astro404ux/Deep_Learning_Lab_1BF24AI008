"""
Program 2: Plain vs Residual CNN, augmentation + BatchNorm,
frozen vs partial fine-tuning of a pretrained MobileNetV2 on a CIFAR-10 subset,
feature-map visualisation and Grad-CAM.

Run:  python program2.py
Outputs (figures + summary) are saved in the 'results' folder next to this file.
"""
import os
import time
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms as T

import matplotlib
matplotlib.use("Agg")  # save figures to files, no pop-up windows
import matplotlib.pyplot as plt

# ----------------------------- Settings ------------------------------------
SEED = 42
N_TRAIN = 2000          # CIFAR-10 training subset size (increase for better accuracy)
N_TEST = 1000           # CIFAR-10 test subset size
BATCH = 64
EPOCHS_SCRATCH = 8      # plain / residual CNNs
EPOCHS_TL = 4           # transfer learning runs
IMG_SIZE_TL = 96        # CIFAR images are upscaled from 32 to 96 for MobileNetV2
UNFREEZE_LAST = 4       # number of final MobileNetV2 blocks unfrozen in partial fine-tuning

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "results")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------- Data ----------------------------------------
def make_loaders(train_tf, test_tf):
    """Same random subset every time (fixed seed), different transforms."""
    train_full = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=train_tf)
    test_full = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=test_tf)
    rs = np.random.RandomState(SEED)
    tr_idx = rs.permutation(len(train_full))[:N_TRAIN]
    te_idx = rs.permutation(len(test_full))[:N_TEST]
    train_ds, test_ds = Subset(train_full, tr_idx), Subset(test_full, te_idx)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=0)
    return train_loader, test_loader, test_ds


def denorm(img, mean, std):
    """Tensor (3,H,W) -> numpy (H,W,3) in [0,1]."""
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (img.cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


# ----------------------------- Models (from scratch) -----------------------
def norm_layer(channels, use_bn):
    return nn.BatchNorm2d(channels) if use_bn else nn.Identity()


class Block(nn.Module):
    """Two 3x3 convs. If residual=True, the input is added back (skip connection)."""

    def __init__(self, cin, cout, stride, residual, use_bn):
        super().__init__()
        bias = not use_bn
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=bias)
        self.bn1 = norm_layer(cout, use_bn)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=bias)
        self.bn2 = norm_layer(cout, use_bn)
        self.residual = residual
        self.shortcut = nn.Identity()
        if residual and (stride != 1 or cin != cout):
            # 1x1 conv so the shapes match for the addition
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=bias), norm_layer(cout, use_bn))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.shortcut(x)
        return F.relu(out)


class SmallCNN(nn.Module):
    """Same depth for plain and residual versions, so the comparison is fair."""

    def __init__(self, residual, use_bn, num_classes=10):
        super().__init__()
        bias = not use_bn
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1, bias=bias),
                                  norm_layer(32, use_bn), nn.ReLU())
        self.layer1 = nn.Sequential(Block(32, 32, 1, residual, use_bn),
                                    Block(32, 32, 1, residual, use_bn))
        self.layer2 = nn.Sequential(Block(32, 64, 2, residual, use_bn),
                                    Block(64, 64, 1, residual, use_bn))
        self.layer3 = nn.Sequential(Block(64, 128, 2, residual, use_bn),
                                    Block(128, 128, 1, residual, use_bn))
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


# ----------------------------- Training utilities --------------------------
def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters()
               if (p.requires_grad or not trainable_only))


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        total_loss += criterion(out, y).item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        n += y.size(0)
    return total_loss / n, correct / n


def train_model(name, model, train_loader, test_loader, epochs, optimizer, frozen_blocks=None):
    """frozen_blocks: for MobileNetV2, number of leading feature blocks kept in eval mode
    (so frozen BatchNorm layers do not update their running statistics)."""
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    hist = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    start = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        if frozen_blocks is not None:
            for blk in model.features[:frozen_blocks]:
                blk.eval()
        total_loss, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += y.size(0)
        te_loss, te_acc = evaluate(model, test_loader)
        hist["train_loss"].append(total_loss / n)
        hist["train_acc"].append(correct / n)
        hist["test_loss"].append(te_loss)
        hist["test_acc"].append(te_acc)
        print(f"[{name}] epoch {ep:2d}/{epochs}  train loss {total_loss / n:.3f}  "
              f"train acc {correct / n:.3f}  test acc {te_acc:.3f}")
    hist["time_sec"] = time.time() - start
    return hist


# ----------------------------- Visualisation -------------------------------
def plot_curves(histories, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for name, h in histories.items():
        ax[0].plot(range(1, len(h["train_loss"]) + 1), h["train_loss"], label=name)
        ax[1].plot(range(1, len(h["test_acc"]) + 1), h["test_acc"], label=name)
    ax[0].set_title("Training loss")
    ax[1].set_title("Test accuracy")
    for a in ax:
        a.set_xlabel("Epoch")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def show_feature_maps(model, img, path, n_maps=8):
    """Feature maps after the stem, layer1 and layer3 of the residual CNN."""
    acts, hooks = {}, []
    layers = ["stem", "layer1", "layer3"]
    for lname in layers:
        hooks.append(getattr(model, lname).register_forward_hook(
            lambda m, i, o, n=lname: acts.__setitem__(n, o.detach().cpu())))
    model.eval()
    with torch.no_grad():
        model(img.unsqueeze(0).to(DEVICE))
    for h in hooks:
        h.remove()

    fig, axes = plt.subplots(len(layers), n_maps + 1, figsize=(2 * (n_maps + 1), 2 * len(layers)))
    for r, lname in enumerate(layers):
        axes[r][0].imshow(denorm(img, CIFAR_MEAN, CIFAR_STD))
        axes[r][0].set_ylabel(lname, fontsize=11)
        for c in range(n_maps):
            axes[r][c + 1].imshow(acts[lname][0, c], cmap="viridis")
        for a in axes[r]:
            a.set_xticks([])
            a.set_yticks([])
    axes[0][0].set_title("input", fontsize=9)
    for c in range(n_maps):
        axes[0][c + 1].set_title(f"channel {c}", fontsize=9)
    fig.suptitle("Feature maps of the Residual CNN")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def grad_cam(model, x):
    """Grad-CAM on the last conv feature map of MobileNetV2 (model.features[-1]).
    Returns the heatmaps (N,H,W) in [0,1] and the predicted classes."""
    model.eval()
    x = x.clone().to(DEVICE).requires_grad_(True)   # makes gradients flow even if backbone is frozen
    feats = model.features(x)
    feats.retain_grad()
    logits = model.classifier(torch.flatten(F.adaptive_avg_pool2d(feats, 1), 1))
    pred = logits.argmax(1)
    model.zero_grad()
    logits.gather(1, pred.view(-1, 1)).sum().backward()
    weights = feats.grad.mean(dim=(2, 3), keepdim=True)          # importance of each channel
    cam = F.relu((weights * feats).sum(1, keepdim=True))         # weighted sum of feature maps
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam - cam.amin(dim=(2, 3), keepdim=True)
    cam = cam / (cam.amax(dim=(2, 3), keepdim=True) + 1e-8)
    return cam.squeeze(1).detach().cpu().numpy(), pred.detach().cpu()


def plot_gradcam(models_dict, images, labels, path):
    cams = {}
    for name, m in models_dict.items():
        cams[name], preds = grad_cam(m, images)
        cams[name] = (cams[name], preds)
    n, cols = images.size(0), 1 + len(models_dict)
    fig, axes = plt.subplots(n, cols, figsize=(2.6 * cols, 2.6 * n))
    for i in range(n):
        img = denorm(images[i], IMNET_MEAN, IMNET_STD)
        axes[i][0].imshow(img)
        axes[i][0].set_title(f"true: {CLASSES[labels[i]]}", fontsize=9)
        for j, name in enumerate(models_dict):
            cam, preds = cams[name]
            axes[i][j + 1].imshow(img)
            axes[i][j + 1].imshow(cam[i], cmap="jet", alpha=0.45)
            axes[i][j + 1].set_title(f"{name}\npred: {CLASSES[preds[i]]}", fontsize=8)
        for a in axes[i]:
            a.axis("off")
    fig.suptitle("Grad-CAM: where the model looks")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------- Main ----------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(SEED)
    print(f"Device: {DEVICE}")
    summary = {}

    # ===== Part 1: plain vs residual CNN, BatchNorm and augmentation ========
    aug_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                        T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])
    plain_tf = T.Compose([T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])
    test_tf = plain_tf

    train_aug, test_loader, test_ds = make_loaders(aug_tf, test_tf)
    train_noaug, _, _ = make_loaders(plain_tf, test_tf)

    # (name, residual, use_bn, use_augmentation)
    configs = [
        ("Plain + BN + Aug", False, True, True),
        ("Residual + BN + Aug", True, True, True),
        ("Plain, no BN + Aug", False, False, True),
        ("Residual + BN, no Aug", True, True, False),
    ]
    histories, trained = {}, {}
    for name, residual, use_bn, use_aug in configs:
        set_seed(SEED)
        model = SmallCNN(residual=residual, use_bn=use_bn)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        loader = train_aug if use_aug else train_noaug
        histories[name] = train_model(name, model, loader, test_loader, EPOCHS_SCRATCH, opt)
        trained[name] = model
        summary[name] = {"params": count_params(model),
                         "final_test_acc": histories[name]["test_acc"][-1],
                         "best_test_acc": max(histories[name]["test_acc"]),
                         "final_train_acc": histories[name]["train_acc"][-1],
                         "time_sec": round(histories[name]["time_sec"], 1)}
    plot_curves(histories, os.path.join(OUT_DIR, "scratch_curves.png"),
                "Plain vs Residual CNN (BatchNorm / augmentation ablation)")

    # Feature maps of the residual CNN for one test image
    sample_img, _ = test_ds[0]
    show_feature_maps(trained["Residual + BN + Aug"], sample_img,
                      os.path.join(OUT_DIR, "feature_maps.png"))

    # ===== Part 2: pretrained MobileNetV2, frozen vs partial fine-tuning =====
    tl_train_tf = T.Compose([T.Resize(IMG_SIZE_TL), T.RandomCrop(IMG_SIZE_TL, padding=8),
                             T.RandomHorizontalFlip(), T.ToTensor(),
                             T.Normalize(IMNET_MEAN, IMNET_STD)])
    tl_test_tf = T.Compose([T.Resize(IMG_SIZE_TL), T.ToTensor(),
                            T.Normalize(IMNET_MEAN, IMNET_STD)])
    tl_train, tl_test, tl_test_ds = make_loaders(tl_train_tf, tl_test_tf)

    def build_mobilenet():
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.last_channel, 10)   # new 10-class head
        return m

    n_blocks = len(build_mobilenet().features)  # 19 blocks
    tl_histories, tl_models = {}, {}

    # (a) Frozen feature extraction: only the new classifier is trained
    set_seed(SEED)
    frozen = build_mobilenet()
    for p in frozen.features.parameters():
        p.requires_grad = False
    opt = torch.optim.Adam(frozen.classifier.parameters(), lr=1e-3)
    tl_histories["Frozen features"] = train_model(
        "Frozen", frozen, tl_train, tl_test, EPOCHS_TL, opt, frozen_blocks=n_blocks)
    tl_models["Frozen"] = frozen

    # (b) Partial fine-tuning: last UNFREEZE_LAST blocks + classifier are trained
    set_seed(SEED)
    partial = build_mobilenet()
    n_frozen = n_blocks - UNFREEZE_LAST
    for blk in partial.features[:n_frozen]:
        for p in blk.parameters():
            p.requires_grad = False
    opt = torch.optim.Adam([
        {"params": partial.features[n_frozen:].parameters(), "lr": 1e-4},   # small LR for pretrained layers
        {"params": partial.classifier.parameters(), "lr": 1e-3}])
    tl_histories["Partial fine-tuning"] = train_model(
        "Partial FT", partial, tl_train, tl_test, EPOCHS_TL, opt, frozen_blocks=n_frozen)
    tl_models["Partial fine-tuned"] = partial

    for name, model in [("Frozen features", frozen), ("Partial fine-tuning", partial)]:
        h = tl_histories[name]
        summary["MobileNetV2 - " + name] = {
            "params_total": count_params(model),
            "params_trainable": count_params(model, trainable_only=True),
            "final_test_acc": h["test_acc"][-1],
            "best_test_acc": max(h["test_acc"]),
            "final_train_acc": h["train_acc"][-1],
            "time_sec": round(h["time_sec"], 1)}
    plot_curves(tl_histories, os.path.join(OUT_DIR, "transfer_curves.png"),
                "MobileNetV2: frozen vs partial fine-tuning")

    # ===== Part 3: Grad-CAM (one test image from each of the first 6 classes found) ====
    targets = [tl_test_ds.dataset.targets[i] for i in tl_test_ds.indices]
    chosen, seen = [], set()
    for k, t in enumerate(targets):
        if t not in seen:
            seen.add(t)
            chosen.append(k)
        if len(chosen) == 6:
            break
    images = torch.stack([tl_test_ds[k][0] for k in chosen])
    labels = [targets[k] for k in chosen]
    plot_gradcam(tl_models, images, labels, os.path.join(OUT_DIR, "gradcam.png"))

    # ===== Save + print summary =====
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n================ SUMMARY ================")
    print(f"{'Model':35s} {'Test acc':>9s} {'Best':>7s} {'Time(s)':>8s}")
    for name, s in summary.items():
        print(f"{name:35s} {s['final_test_acc']:9.3f} {s['best_test_acc']:7.3f} {s['time_sec']:8.1f}")
    print(f"\nFigures and summary.json saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()