"""Fine-tune a pretrained CNN on an ImageFolder dataset.

data/
  train/<class_name>/*.jpg
  val/<class_name>/*.jpg
"""
import argparse, json, os

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_model(arch, n_classes):
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    else:
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    return m


def run_epoch(model, loader, loss_fn, device, opt=None):
    train = opt is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, leave=False):
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    return loss_sum / total, correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--arch", choices=["resnet18", "efficientnet_b0"], default="resnet18")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="model.pth")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tf_train = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
                                   transforms.ColorJitter(0.2, 0.2, 0.2), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    tf_val = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    train_ds = datasets.ImageFolder(os.path.join(a.data, "train"), tf_train)
    val_ds = datasets.ImageFolder(os.path.join(a.data, "val"), tf_val)
    train_dl = DataLoader(train_ds, a.bs, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, a.bs, num_workers=2)

    model = build_model(a.arch, len(train_ds.classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best = 0.0
    for ep in range(1, a.epochs + 1):
        tl, ta = run_epoch(model, train_dl, loss_fn, device, opt)
        vl, va = run_epoch(model, val_dl, loss_fn, device)
        sched.step()
        print(f"epoch {ep:02d} | train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {va:.3f}")
        if va > best:
            best = va
            torch.save({"arch": a.arch, "classes": train_ds.classes, "state": model.state_dict()}, a.out)
    json.dump({"best_val_acc": best, "classes": train_ds.classes}, open("metrics.json", "w"), indent=2)
    print(f"Best val acc: {best:.3f} -> saved {a.out}")


if __name__ == "__main__":
    main()
