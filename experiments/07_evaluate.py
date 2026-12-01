import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from common import FEATS, MAX_FRAMES, MODELS, OUT, SPLITS, SeqLSTM, load_splits, read_csv, seq_frames


def predict(seqs, lstm):
    single, average, ours = [], [], []
    for seq_id, _ in seqs:
        d = np.load(FEATS / f"{seq_id}.npz")
        probs, feats = d["probs"], torch.from_numpy(d["feats"].astype(np.float32))[None]
        single.append(probs[len(probs) // 2])
        average.append(probs.mean(0))
        with torch.no_grad():
            ours.append(lstm(feats, torch.tensor([feats.shape[1]])).softmax(1)[0].numpy())
    return {"Single frame (CNN)": np.array(single), "Frame average (CNN)": np.array(average),
            "CNN + LSTM": np.array(ours)}


def summary(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, p), precision=pr, recall=rc, f1=f1)


def plot_history(name, title):
    h = json.loads((OUT / f"history_{name}.json").read_text())
    ep = [r["epoch"] for r in h]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, key in zip(ax, ("loss", "acc")):
        a.plot(ep, [r[f"train_{key}"] for r in h], label="train")
        a.plot(ep, [r[f"val_{key}"] for r in h], label="validation")
        a.set_xlabel("epoch"), a.set_ylabel("loss" if key == "loss" else "accuracy"), a.legend(), a.grid(alpha=.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUT / f"curves_{name}.png", dpi=150)
    plt.close(fig)


def plot_examples(seqs, y, probs, classes, want_correct, fname, n=6):
    pred = probs.argmax(1)
    idx = [i for i in range(len(y)) if (pred[i] == y[i]) == want_correct][:n]
    if not idx:
        return
    fig, ax = plt.subplots(len(idx), 3, figsize=(9, 1.9 * len(idx)), squeeze=False)
    for r, i in enumerate(idx):
        frames = seq_frames(seqs[i][0])
        for c, f in enumerate((frames[0], frames[len(frames) // 2], frames[-1])):
            ax[r, c].imshow(Image.open(f))
            ax[r, c].axis("off")
        ax[r, 1].set_title(f"true: {classes[y[i]]}   predicted: {classes[pred[i]]} ({probs[i].max():.0%})",
                           fontsize=9, color="green" if want_correct else "red")
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    splits, classes = load_splits()
    lstm = SeqLSTM(len(classes))
    lstm.load_state_dict(torch.load(MODELS / "lstm.pt", map_location="cpu")["state"])
    lstm.eval()

    results = {}
    for split in ("val", "test"):
        y = np.array([lab for _, lab in splits[split]])
        probs = predict(splits[split], lstm)
        results[split] = {name: summary(y, p.argmax(1)) for name, p in probs.items()}

    seqs = splits["test"]
    pred = probs["CNN + LSTM"].argmax(1)

    lines = ["| Method | Accuracy | Precision | Recall | F1 |", "|---|---|---|---|---|"]
    for name, m in results["test"].items():
        lines.append(f"| {name} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |")
    table = "\n".join(lines)
    report = classification_report(y, pred, target_names=classes, digits=3, zero_division=0)
    (OUT / "test_report.md").write_text(
        f"# Test results ({len(y)} sequences, {len(classes)} species)\n\n"
        f"Precision, recall and F1 are macro averages (every species counts equally).\n\n{table}\n\n"
        f"## Per-class report, CNN + LSTM\n\n```\n{report}\n```\n")
    print(table, "\n\n", report)
    results["per_class"] = classification_report(y, pred, target_names=classes, output_dict=True, zero_division=0)
    results["n"] = {k: len(v) for k, v in splits.items()}
    (OUT / "metrics.json").write_text(json.dumps(results, indent=1))

    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=90)
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted species"), ax.set_ylabel("true species")
    ax.set_title("Confusion matrix, CNN + LSTM, test set")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    pairs = sorted(((cm[i, j], classes[i], classes[j]) for i in range(len(classes))
                    for j in range(len(classes)) if i != j and cm[i, j]), reverse=True)
    (OUT / "top_confusions.txt").write_text("\n".join(f"{n}x  {a} -> predicted {b}" for n, a, b in pairs[:15]))

    n_frames = np.array([len(seq_frames(s)) for s, _ in seqs])
    short = n_frames < MAX_FRAMES
    by_len = {f"fewer than {MAX_FRAMES} frames": short, f"{MAX_FRAMES} frames": ~short}
    (OUT / "accuracy_by_length.txt").write_text("\n".join(
        f"{k}: n={m.sum()}, " + ", ".join(f"{name} {(p.argmax(1)[m] == y[m]).mean():.3f}" for name, p in probs.items())
        for k, m in by_len.items() if m.any()))

    rows = read_csv(SPLITS)
    train_scenes = {r["scene_group"] for r in rows if r["split"] == "train"}
    scene = {r["seq_id"]: r["scene_group"] for r in rows}
    seen = np.array([scene[s] in train_scenes for s, _ in seqs])
    (OUT / "accuracy_by_scene.txt").write_text("\n".join(
        f"{k}: n={m.sum()}, " + ", ".join(f"{name} {(p.argmax(1)[m] == y[m]).mean():.3f}" for name, p in probs.items())
        for k, m in {"scene also in training": seen, "new scene": ~seen}.items() if m.any()))
    results["by_scene"] = {k: {"n": int(m.sum()), **{name: float((p.argmax(1)[m] == y[m]).mean()) for name, p in probs.items()}}
                           for k, m in {"seen": seen, "new": ~seen}.items()}
    (OUT / "metrics.json").write_text(json.dumps(results, indent=1))

    plot_history("cnn", "CNN fine-tuning (frame level)")
    plot_history("lstm", "LSTM training (sequence level)")
    plot_examples(seqs, y, probs["CNN + LSTM"], classes, True, "examples_correct.png")
    plot_examples(seqs, y, probs["CNN + LSTM"], classes, False, "examples_wrong.png")
    print("figures and tables written to", OUT)
