import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

import foundation as F
import pipeline as P
from common import BOXES, DATA, FEATS_FM, FEATURE_SETS, MODELS, OUT, crop_view, load_splits, read_csv, seq_features

KINDS = [k for k in FEATURE_SETS if (MODELS / ("lstm.pt" if k == "convnext" else f"lstm_{k}.pt")).exists()]
RANKS = ("class", "order", "family", "genus", "species")


def summary(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, p), precision=pr, recall=rc, f1=f1)


def lstm_probs(kind, seqs, classes):
    m = P.load_lstm(kind, len(classes), "cpu")
    out = []
    for s, _ in seqs:
        x = torch.from_numpy(seq_features(s, kind)[0])[None]
        with torch.no_grad():
            out.append(m(x, torch.tensor([x.shape[1]])).softmax(1)[0].numpy())
    return np.array(out)


def score(d, truth, classes):
    return P.score(d, truth)


def v2_answer(probs, classes):
    return {"verdict": "known", "known": {"cls": classes[int(probs.argmax())]}}


def missouri_inputs(seqs, classes, spec):
    boxes = {}
    for r in read_csv(BOXES):
        boxes.setdefault(r["seq_id"], []).append(float(r["confidence"] or 0) if r["source"] == "detector" else 0.0)
    items = []
    for (s, y), sp in zip(seqs, spec):
        sn = np.load(FEATS_FM / f"{s}.sn.npz")["probs"].astype(np.float32)
        bc = np.load(FEATS_FM / f"{s}.bc.npz")["emb"].astype(np.float32)
        animal = np.array(boxes[s][:len(sn)])
        op = P.opinions(sn, bc, np.maximum(animal, 0.05), classes)
        items.append({"spec": sp, "op": op, "animal": animal.max(), "person": 0.0, "vehicle": 0.0,
                      "truth": P.class_truth(classes[y]), "y": y})
    return items


def wild_inputs(rows, classes, kind):
    import pickle
    cache = DATA / "wild" / f"inputs_{kind}.pkl"
    done = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    todo = [r for r in rows if r["item"] not in done]
    for it in _wild_inputs(todo, classes, kind) if todo else []:
        done[it["row"]["item"]] = it
    cache.write_bytes(pickle.dumps(done))
    return [done[r["item"]] for r in rows]


def _wild_inputs(rows, classes, kind):
    from common import describe
    import demo
    v2 = P.load_lstm("convnext", len(classes), demo.DEV)
    items = []
    for r in rows:
        files = sorted((DATA / "wild" / r["item"]).glob("*.jpg"))
        full = [Image.open(p).convert("RGB") for p in files]
        boxes, exact, _, animal, person, vehicle = P.find_animals(full)
        crops = [crop_view(im, b) for im, b in zip(full, boxes)]
        _, belief = demo.specialist(full, crops)
        conv, _ = describe(demo.cnn(), full, crops, demo.DEV)
        with torch.no_grad():
            v2p = v2(conv[None].float(), torch.tensor([len(full)])).softmax(1)[0].cpu().numpy()
        sn, _ = F.speciesnet([P.exact_crop(im, b) for im, b in zip(full, exact)])
        op = P.opinions(sn, F.bioclip_embed(crops), np.maximum(animal, 0.05), classes)
        truth = {"kind": r["kind"], **{k: r[k] for k in RANKS if r.get(k)}}
        items.append({"spec": belief[-1], "v2": v2p, "op": op, "animal": animal.max(), "person": person.max(),
                      "vehicle": vehicle.max(), "truth": truth, "row": r})
        print(f"  {r['item']:28s} truth {r['truth']:22s} -> {P.fuse(belief[-1], op, animal.max(), person.max(), vehicle.max(), classes)['verdict']}", flush=True)
    return items


def run_fuse(it, classes, w, unsure):
    return P.fuse(it["spec"], it["op"], it["animal"], it["person"], it["vehicle"], classes, w, unsure)


def rates(items, classes, w, unsure, v2=False):
    sc = [score(v2_answer(it["v2"] if "v2" in it else it["spec"], classes) if v2 else run_fuse(it, classes, w, unsure),
                it["truth"], classes) for it in items]
    m = {k: float(np.mean([s[k] for s in sc])) for k in ("ok", "honest", "wrong")}
    for r in ("species", "genus", "family"):
        vals = [s[r] for s in sc if s[r] is not None]
        m[r] = float(np.mean(vals)) if vals else float("nan")
    return m


if __name__ == "__main__":
    splits, classes = load_splits()
    metrics = {}

    print("LSTM inputs available:", KINDS)
    yv = np.array([y for _, y in splits["val"]])
    yt = np.array([y for _, y in splits["test"]])
    val_acc = {k: accuracy_score(yv, lstm_probs(k, splits["val"], classes).argmax(1)) for k in KINDS}
    print("validation accuracy per LSTM input:", {k: round(v, 3) for k, v in val_acc.items()})
    kind = max(val_acc, key=val_acc.get)
    va = missouri_inputs(splits["val"], classes, lstm_probs(kind, splits["val"], classes))
    fused20 = lambda items, w: [classes.index(P.fuse(i["spec"], i["op"], i["animal"], 0, 0, classes, w)["known"]["cls"]) for i in items]
    fused_val = {w: accuracy_score(yv, fused20(va, w)) for w in (0.0, 0.25, 0.5, 0.75, 1.0)}
    w_spec = max(fused_val, key=fused_val.get)
    print("validation accuracy per fusion weight of our model:", fused_val)

    te = missouri_inputs(splits["test"], classes, lstm_probs(kind, splits["test"], classes))
    v2_test = lstm_probs("convnext", splits["test"], classes)
    rows = {
        "v2: ConvNeXt CNN + LSTM (our previous model)": v2_test.argmax(1),
        "SpeciesNet alone (zero-shot, mapped to our 20)": np.array([(i["op"]["sn"] @ F.sn_to_ours(tuple(classes))).argmax() for i in te]),
        "BioCLIP 2 alone (zero-shot, mapped to our 20)": np.array([(i["op"]["bc"] @ F.bc_to_ours(tuple(classes))).argmax() for i in te]),
        f"v3 specialist: LSTM on {kind} features": np.array([i["spec"].argmax() for i in te]),
        "v3 fused: specialist + SpeciesNet + BioCLIP 2": np.array(fused20(te, w_spec)),
    }
    metrics["missouri_test_closed_set"] = {k: summary(yt, p) for k, p in rows.items()}
    metrics["choices"] = {"features": kind, "val_acc_per_features": val_acc, "w_spec": w_spec, "val_acc_per_w": fused_val}

    wild = read_csv(DATA / "wild" / "wild.csv")
    (MODELS / "v3.json").write_text(json.dumps({"features": kind, "w_spec": w_spec, "unsure_below": 45}, indent=1))
    print("running the full pipeline on", len(wild), "real-world items")
    wv = wild_inputs([r for r in wild if r["split"] == "val"], classes, kind)
    wt = wild_inputs([r for r in wild if r["split"] == "test"], classes, kind)

    def objective(u):
        a, b = rates(va, classes, w_spec, u), rates(wv, classes, w_spec, u)
        return (a["ok"] + b["ok"] + 0.5 * (a["honest"] - a["ok"]) + 0.5 * (b["honest"] - b["ok"])) / 2
    tune = {u: objective(u) for u in (30, 35, 40, 45, 50, 55, 60)}
    unsure = max(tune, key=tune.get)
    print("validation objective per 'not sure' threshold:", {k: round(v, 3) for k, v in tune.items()})
    (MODELS / "v3.json").write_text(json.dumps({"features": kind, "w_spec": w_spec, "unsure_below": unsure}, indent=1))
    metrics["choices"]["unsure_below"], metrics["choices"]["val_objective"] = unsure, tune

    metrics["missouri_test_open"] = {"v2": rates([{**i, "v2": p} for i, p in zip(te, v2_test)], classes, w_spec, unsure, v2=True),
                                     "v3": rates(te, classes, w_spec, unsure)}
    metrics["wild_test"] = {"v2": rates(wt, classes, w_spec, unsure, v2=True), "v3": rates(wt, classes, w_spec, unsure)}
    groups = {}
    for it in wt:
        key = it["row"]["dataset"] if it["truth"]["kind"] == "animal" else f"{it['truth']['kind']}"
        groups.setdefault(key, []).append(it)
    metrics["wild_test_by_group"] = {g: {"n": len(v), "v2": rates(v, classes, w_spec, unsure, v2=True),
                                         "v3": rates(v, classes, w_spec, unsure)} for g, v in groups.items()}
    verdicts = Counter(run_fuse(i, classes, w_spec, unsure)["verdict"] for i in te)
    metrics["missouri_test_verdicts"] = dict(verdicts)
    metrics["wild_examples"] = [{"item": i["row"]["item"], "truth": i["row"]["truth"],
                                 **{k: run_fuse(i, classes, w_spec, unsure)[k] for k in ("verdict", "trust")},
                                 "name": run_fuse(i, classes, w_spec, unsure)["open_name"]["common"],
                                 "v2": classes[int(i["v2"].argmax())]} for i in wt]
    (OUT / "metrics_v3.json").write_text(json.dumps(metrics, indent=1, default=float))

    L = ["# Version 3 results\n", f"Choices made on validation only: LSTM input = **{kind}**, weight of our model in the fusion = **{w_spec}**, "
         f"'not sure' below fuzzy support **{unsure}**.\n",
         "Honesty note: the test sets were scored twice. The first run (v3.0, kept in `v3.0_report.md`) showed the fuzzy "
         "layer was too cautious on our own species. The rules were then changed by looking at the **validation** sets only "
         "(v3.1, this file).\n", "## A. Missouri test, 291 sequences, 20 known species (closed set)\n",
         "| Method | Accuracy | Precision | Recall | F1 |", "|---|---|---|---|---|"]
    L += [f"| {k} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |" for k, m in metrics["missouri_test_closed_set"].items()]
    L += ["\n## B. Real world (open set): answers scored by taxonomy\n",
          "*right* = correct at the most specific level the label gives; *honest* = right, or 'not sure' / a correct group; "
          "*wrong* = a confident false answer.\n", "| Test set | n | Version | Right | Honest | Wrong | Species | Genus | Family |", "|---|---|---|---|---|---|---|---|---|"]

    def line(name, n, ver, m):
        f = lambda x: "–" if x != x else f"{x:.0%}"
        return f"| {name} | {n} | {ver} | {f(m['ok'])} | {f(m['honest'])} | {f(m['wrong'])} | {f(m['species'])} | {f(m['genus'])} | {f(m['family'])} |"
    L += [line("Missouri test", len(te), v, metrics["missouri_test_open"][v]) for v in ("v2", "v3")]
    L += [line("All real-world test", len(wt), v, metrics["wild_test"][v]) for v in ("v2", "v3")]
    for g, d in metrics["wild_test_by_group"].items():
        L += [line(g, d["n"], v, d[v]) for v in ("v2", "v3")]
    L += [f"\nVerdicts on the Missouri test: {dict(verdicts)}\n", "## Real-world test examples\n",
          "| Item | Truth | v2 said | v3 verdict | v3 answer | Trust |", "|---|---|---|---|---|---|"]
    L += [f"| {e['item']} | {e['truth']} | {e['v2']} | {e['verdict']} | {e['name'] if e['verdict'] in ('identified', 'partial') else ''} | {e['trust']} |"
          for e in metrics["wild_examples"]]
    (OUT / "v3_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    cm = confusion_matrix(yt, rows["v3 fused: specialist + SpeciesNet + BioCLIP 2"], labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=90), ax.set_yticks(range(len(classes)), classes)
    for a in range(len(classes)):
        for b in range(len(classes)):
            if cm[a, b]:
                ax.text(b, a, cm[a, b], ha="center", va="center", fontsize=8, color="white" if cm[a, b] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted species"), ax.set_ylabel("true species"), ax.set_title("Confusion matrix, v3 fused, Missouri test")
    fig.tight_layout(), fig.savefig(OUT / "confusion_matrix_v3.png", dpi=150)
