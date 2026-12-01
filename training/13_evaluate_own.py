import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, precision_recall_fscore_support

import fuzzy_decide as FZ
import pipeline as P
from common import BOXES, DATA, ROOT, SPLITS_V4, read_csv, seq_features

OUT = ROOT / "outputs"
AREAS = ["Missouri", "ENA24", "Snapshot Kruger"]


def run(model, seq_ids):
    finals, alone = [], []
    with torch.no_grad():
        for s in seq_ids:
            f = torch.from_numpy(seq_features(s, "convnext")[0])
            finals.append(model(f[None], torch.tensor([len(f)])).softmax(1)[0].numpy())
            alone.append(model(f[:, None], torch.ones(len(f), dtype=torch.long)).softmax(1).argmax(1).numpy())
    return np.array(finals), alone


def scores(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return {"n": len(y), "accuracy": accuracy_score(y, p), "precision": pr, "recall": rc, "f1": f1}


if __name__ == "__main__":
    rows = [r for r in read_csv(SPLITS_V4) if r["split"] == "test"]
    model = P.load_lstm("convnext", v4=True)
    classes = model.classes
    idx = {c: i for i, c in enumerate(classes)}
    ids, y = [r["seq_id"] for r in rows], np.array([idx[r["label"]] for r in rows])
    area = np.array([r["dataset"] for r in rows])
    final, alone = run(model, ids)
    pred = final.argmax(1)

    conf = {}
    for r in read_csv(BOXES) + read_csv(DATA / "boxes_more.csv"):
        if r["source"] == "detector":
            conf[r["seq_id"]] = max(conf.get(r["seq_id"], 0.0), float(r["confidence"] or 0))
    verdict = []
    for s, f, a in zip(ids, final, alone):
        o = np.argsort(-f)
        x = {"animal": conf.get(s, 0.0),
             "conf": float(f[o[0]]), "margin": float(f[o[0]] - f[o[1]]), "agree": float((a == o[0]).mean())}
        verdict.append(FZ.decide(x)["verdict"])
    verdict = np.array(verdict)

    m = {"classes": len(classes), "closed": {}, "fuzzy": {}}
    for name, mask in [("All three areas", np.ones(len(y), bool))] + [(a, area == a) for a in AREAS]:
        m["closed"][name] = scores(y[mask], pred[mask])
        known = mask & (verdict == "known")
        m["fuzzy"][name] = {"known_share": known.sum() / mask.sum(),
                            "right_when_known": float((pred[known] == y[known]).mean()) if known.any() else None,
                            "not_sure_share": float((mask & (verdict == "unsure")).sum() / mask.sum())}

    v2 = P.load_lstm("convnext")
    mo = area == "Missouri"
    f2, _ = run(v2, list(np.array(ids)[mo]))
    y2 = np.array([v2.classes.index(classes[k]) for k in y[mo]])
    m["closed"]["Missouri · v2 (20 species only)"] = scores(y2, f2.argmax(1))

    (OUT / "metrics_own.json").write_text(json.dumps(m, indent=1, default=float))

    fig, ax = plt.subplots(figsize=(16, 16))
    ConfusionMatrixDisplay.from_predictions(y, pred, labels=range(len(classes)), display_labels=[c.replace("_", " ") for c in classes],
                                            ax=ax, colorbar=False, xticks_rotation=90, include_values=False, cmap="Greens")
    ax.set_title("Confusion matrix · test sets of all three areas · our CNN + LSTM (53 species)")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix_own.png", dpi=110)

    lines = ["# Final system: our own CNN + LSTM, 53 species, three areas (test)", "",
             "| Test set | Sequences | Accuracy | Precision | Recall | F1 |", "|---|---|---|---|---|---|"]
    lines += [f"| {k} | {v['n']} | {v['accuracy']:.3f} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} |" for k, v in m["closed"].items()]
    lines += ["", "Fuzzy layer ('not sure' below 50 support):", "", "| Test set | Says KNOWN | Right when KNOWN | Says NOT SURE |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['known_share']:.0%} | {v['right_when_known']:.0%} | {v['not_sure_share']:.0%} |" for k, v in m["fuzzy"].items()]
    (OUT / "own_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
