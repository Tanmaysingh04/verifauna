import argparse
import json

import numpy as np
import torch
import torch.nn as nn

from common import (FEATURE_SETS, MAX_FRAMES, MODELS, OUT, SPLITS, SPLITS_V4, SeqLSTM, device, feat_dim, load_splits,
                    seq_features, set_seed)


def load_split(seqs, kind="convnext"):
    x = torch.zeros(len(seqs), 2, MAX_FRAMES, feat_dim(kind))
    lengths, labels = [], []
    for i, (seq_id, y) in enumerate(seqs):
        normal, mirrored = seq_features(seq_id, kind)
        n = len(normal)
        x[i, 0, :n], x[i, 1, :n] = torch.from_numpy(normal), torch.from_numpy(mirrored)
        lengths.append(n)
        labels.append(y)
    return x, torch.tensor(lengths), torch.tensor(labels)


def model_path(kind, v4=False):
    if v4:
        return MODELS / f"lstm_v4_{kind}.pt"
    return MODELS / ("lstm.pt" if kind == "convnext" else f"lstm_{kind}.pt")


def augment(x, lengths, frame_drop):
    out = torch.zeros(len(x), x.shape[2], x.shape[3])
    new_len = []
    for i in range(len(x)):
        keep = [t for t in range(lengths[i]) if torch.rand(1).item() >= frame_drop]
        keep = keep or [torch.randint(lengths[i], (1,)).item()]
        out[i, : len(keep)] = x[i, torch.randint(2, (1,)).item(), keep]
        new_len.append(len(keep))
    return out, torch.tensor(new_len)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--frame-drop", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-save", action="store_true", help="only print the validation result (for experiments)")
    ap.add_argument("--features", default="convnext", choices=list(FEATURE_SETS),
                    help="frame summary: our ConvNeXt, SpeciesNet (sn), BioCLIP 2 (bc) or a combination")
    ap.add_argument("--v4", action="store_true", help="version 4: Missouri + 35 more species (data/splits_v4.csv)")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    splits, classes = load_splits(SPLITS_V4 if args.v4 else SPLITS)
    xtr, ltr, ytr = load_split(splits["train"], args.features)
    xva, lva, yva = load_split(splits["val"], args.features)
    xva, yva = xva[:, 0].to(dev), yva.to(dev)
    suffix = ("_v4" if args.v4 else "") + ("" if args.features == "convnext" else f"_{args.features}")

    model = SeqLSTM(len(classes), feat_dim=feat_dim(args.features)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr))
        tr_loss = tr_correct = 0
        for i in range(0, len(perm), 64):
            b = perm[i : i + 64]
            xb, lb = augment(xtr[b], ltr[b], args.frame_drop)
            out = model(xb.to(dev), lb)
            loss = loss_fn(out, ytr[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(b)
            tr_correct += (out.argmax(1).cpu() == ytr[b]).sum().item()
        sched.step()
        model.eval()
        with torch.no_grad():
            out = model(xva, lva)
            va_loss, va_acc = loss_fn(out, yva).item(), (out.argmax(1) == yva).float().mean().item()
        history.append(dict(epoch=epoch, train_loss=tr_loss / len(ytr), train_acc=tr_correct / len(ytr),
                            val_loss=va_loss, val_acc=va_acc))
        if not args.no_save:
            print(f"epoch {epoch}: train loss {history[-1]['train_loss']:.3f} acc {history[-1]['train_acc']:.3f}"
                  f" | val loss {va_loss:.3f} acc {va_acc:.3f}", flush=True)
        if va_acc > best:
            best = va_acc
            if not args.no_save:
                torch.save({"state": model.state_dict(), "classes": classes, "features": args.features},
                           model_path(args.features, args.v4))
        if not args.no_save:
            (OUT / f"history_lstm{suffix}.json").write_text(json.dumps(history, indent=1))
    print(f"[{args.features}] best val sequence accuracy {best:.3f} | mean of last 10 epochs {np.mean([h['val_acc'] for h in history[-10:]]):.3f}")
