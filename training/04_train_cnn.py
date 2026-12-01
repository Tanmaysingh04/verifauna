import argparse
import json
import time

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from common import (EVAL_TF, IMG_SIZE, MEAN, MODELS, OUT, STD, FrameCNN, animal_frames, device, load_splits,
                    seq_crops, seq_frames, set_seed)

TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.3, 0.3, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class Frames(Dataset):
    def __init__(self, seqs, tf):
        seen = animal_frames()
        self.items = []
        for s, y in seqs:
            keep = seen.get(s)
            self.items += [(p, y) for p in seq_frames(s) + seq_crops(s) if keep is None or p.stem in keep]
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        return self.tf(Image.open(path).convert("RGB")), y


def run_epoch(model, loader, loss_fn, dev, opt=None, epochs=0):
    model.train(opt is not None)
    total, correct, loss_sum = 0, 0, 0.0
    for step, (x, y) in enumerate(loader):
        x, y = x.to(dev), y.to(dev)
        with torch.set_grad_enabled(opt is not None):
            out = model(x)
            loss = loss_fn(out, y)
        if opt:
            opt.zero_grad()
            loss.backward()
            opt.step()
        total += len(y)
        correct += (out.argmax(1) == y).sum().item()
        loss_sum += loss.item() * len(y)
        if opt and step % 10 == 0:
            (OUT / "progress.json").write_text(json.dumps(
                dict(batch=step + 1, batches=len(loader), loss=loss_sum / total, epochs=epochs)))
    return loss_sum / total, correct / total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5, help="learning rate of the last pretrained stage")
    args = ap.parse_args()

    set_seed()
    dev = device()
    splits, classes = load_splits()
    train = DataLoader(Frames(splits["train"], TRAIN_TF), args.batch, shuffle=True, num_workers=2,
                       persistent_workers=True, drop_last=True)
    val = DataLoader(Frames(splits["val"], EVAL_TF), args.batch, num_workers=2, persistent_workers=True)
    print(f"device={dev} classes={len(classes)} train_pictures={len(train.dataset)} val_pictures={len(val.dataset)}")

    model = FrameCNN(len(classes)).to(dev)
    opt = torch.optim.AdamW([{"params": model.fc.parameters(), "lr": 1e-3},
                             {"params": model.trainable_backbone(), "lr": args.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    MODELS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    history, best = [], 0.0
    for epoch in range(1, args.epochs + 1):
        t = time.time()
        tr_loss, tr_acc = run_epoch(model, train, loss_fn, dev, opt, args.epochs)
        va_loss, va_acc = run_epoch(model, val, loss_fn, dev)
        sched.step()
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc))
        print(f"epoch {epoch}: train loss {tr_loss:.3f} acc {tr_acc:.3f} | val loss {va_loss:.3f} "
              f"acc {va_acc:.3f} | {time.time() - t:.0f}s", flush=True)
        if va_acc > best:
            best = va_acc
            torch.save({"state": model.state_dict(), "classes": classes}, MODELS / "cnn.pt")
        (OUT / "history_cnn.json").write_text(json.dumps(history, indent=1))
    print(f"best val frame accuracy {best:.3f}")
