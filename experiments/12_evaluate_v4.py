import json
import pickle

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import foundation as F
import pipeline as P
from common import (BOXES, DATA, FEATS_FM, MODELS, OUT, SPLITS, SPLITS_V4, crop_view, load_splits, read_csv,
                    seq_features)

HOME = {"Snapshot Kruger": "ZAF", "ENA24": "USA"}


def summary(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, p), precision=pr, recall=rc, f1=f1)


def lstm_on(model, feats):
    x = torch.from_numpy(feats)[None]
    with torch.no_grad():
        return model(x, torch.tensor([x.shape[1]])).softmax(1)[0].numpy()


def detector_conf():
    out = {}
    for path in (BOXES, DATA / "boxes_more.csv"):
        for r in read_csv(path):
            out.setdefault(r["seq_id"], []).append(float(r["confidence"] or 0) if r["source"] == "detector" else 0.0)
    return out


def cached_items(seqs, names, models, det):
    items = []
    for s, y in seqs:
        sn = np.load(FEATS_FM / f"{s}.sn.npz")
        feats = seq_features(s, "sn")[0]
        items.append({"id": s, "truth_cls": names[y], "sn_probs": sn["probs"].astype(np.float32),
                      "bc_emb": np.load(FEATS_FM / f"{s}.bc.npz")["emb"].astype(np.float32),
                      "animal": np.array(det[s][:len(feats)]), "person": 0.0, "vehicle": 0.0,
                      "spec": {k: lstm_on(m, feats) for k, m in models.items()}})
    return items


def wild_items(rows, models):
    cache = DATA / "wild" / "raw_v4.pkl"
    done = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    for r in rows:
        if r["item"] in done:
            continue
        full = [Image.open(p).convert("RGB") for p in sorted((DATA / "wild" / r["item"]).glob("*.jpg"))]
        boxes, exact, _, animal, person, vehicle = P.find_animals(full)
        crops = [crop_view(im, b) for im, b in zip(full, boxes)]
        _, emb = F.speciesnet(crops)
        probs, _ = F.speciesnet([P.exact_crop(im, b) for im, b in zip(full, exact)])
        done[r["item"]] = {"emb": emb.astype(np.float32), "sn_probs": probs, "bc_emb": F.bioclip_embed(crops),
                           "animal": animal, "person": float(person.max()), "vehicle": float(vehicle.max())}
        print("  ", r["item"], flush=True)
    cache.write_bytes(pickle.dumps(done))
    out = []
    for r in rows:
        d = done[r["item"]]
        out.append({**{k: d[k] for k in ("sn_probs", "bc_emb", "animal", "person", "vehicle")}, "row": r,
                    "truth": {"kind": r["kind"], **{k: r[k] for k in P.TAX if r.get(k)}},
                    "spec": {k: lstm_on(m, d["emb"]) for k, m in models.items()}})
    return out


def decide(it, version, models, unsure, country=None):
    classes = models[version].classes
    spec = it["spec"][version]
    if country:
        spec = spec * F.allowed_ours(tuple(classes), country)
    op = P.opinions(it["sn_probs"], it["bc_emb"], np.maximum(it["animal"], 0.05), classes, country)
    return P.fuse(spec, op, float(it["animal"].max()), it["person"], it["vehicle"], classes, 1.0, unsure)


def rates(items, version, models, unsure, use_country=False):
    sc = []
    for it in items:
        country = HOME.get(it["row"]["dataset"]) if use_country and "row" in it else None
        truth = it.get("truth") or P.class_truth(it["truth_cls"])
        sc.append(P.score(decide(it, version, models, unsure, country), truth))
    m = {k: float(np.mean([s[k] for s in sc])) for k in ("ok", "honest", "wrong")}
    for r in ("species", "genus", "family"):
        v = [s[r] for s in sc if s[r] is not None]
        m[r] = float(np.mean(v)) if v else None
    return m


if __name__ == "__main__":
    models = {"v3": P.load_lstm("sn"), "v4": P.load_lstm("sn", v4=True)}
    det = detector_conf()
    sp3, names3 = load_splits(SPLITS)
    sp4, names4 = load_splits(SPLITS_V4)
    rows4 = {r["seq_id"]: r for r in read_csv(SPLITS_V4)}
    new = lambda split: [(s, y) for s, y in sp4[split] if rows4[s]["dataset"] != "Missouri"]
    mo = lambda split: [(s, y) for s, y in sp4[split] if rows4[s]["dataset"] == "Missouri"]

    sets = {f"{name}_{split}": cached_items(seqs(split), names4, models, det)
            for name, seqs in (("missouri", mo), ("new", new)) for split in ("val", "test")}
    wild = read_csv(DATA / "wild" / "wild.csv")
    sets["wild_val"] = wild_items([r for r in wild if r["split"] == "val"], models)
    sets["wild_test"] = wild_items([r for r in wild if r["split"] == "test"], models)

    def objective(version, u):
        parts = [rates(sets[k], version, models, u) for k in ("missouri_val", "new_val", "wild_val")]
        return float(np.mean([p["ok"] + 0.5 * (p["honest"] - p["ok"]) for p in parts]))
    tune = {v: {u: objective(v, u) for u in (30, 40, 50)} for v in ("v3", "v4")}
    best = max(((v, u) for v in tune for u in tune[v]), key=lambda vu: tune[vu[0]][vu[1]])
    print("validation objective:", tune, "-> chosen", best, flush=True)

    closed = {}
    for key, label in (("missouri_test", "Missouri test (original 20 species)"), ("new_test", "New-species test (35 added species)")):
        y = [it["truth_cls"] for it in sets[key]]
        for v in ("v3", "v4"):
            cls = models[v].classes
            closed[f"{label} · {v}"] = summary(y, [cls[int(it["spec"][v].argmax())] for it in sets[key]])

    report = {"choice": {"version": best[0], "unsure_below": best[1], "objective": tune}, "closed": closed,
              "open": {k: {f"{v}{' + location' if loc else ''}": rates(sets[k], v, models, best[1], loc)
                           for v in ("v3", "v4") for loc in ((False, True) if k.startswith("wild") else (False,))}
                       for k in ("missouri_test", "new_test", "wild_test")}}
    (OUT / "metrics_v4.json").write_text(json.dumps(report, indent=1, default=float))
    cfg = {"features": "sn", "w_spec": 1.0, "unsure_below": best[1], "v4": best[0] == "v4"}
    (MODELS / "v3.json").write_text(json.dumps(cfg, indent=1))

    pct = lambda x: "–" if x is None else f"{x:.0%}"
    L = ["# Version 4 results (our model taught 53 species)\n",
         f"Chosen on validation: **{best[0]}**, 'not sure' below **{best[1]}**. Validation objective: {tune}\n",
         "## Closed set (test)\n", "| Test set · model | Accuracy | Macro F1 |", "|---|---|---|"]
    L += [f"| {k} | {m['accuracy']:.3f} | {m['f1']:.3f} |" for k, m in closed.items()]
    L += ["\n## Open set, scored by taxonomy (test)\n", "| Test set | Version | Right | Honest | Wrong | Species | Genus |", "|---|---|---|---|---|---|---|"]
    for k, d in report["open"].items():
        L += [f"| {k} | {v} | {pct(m['ok'])} | {pct(m['honest'])} | {pct(m['wrong'])} | {pct(m['species'])} | {pct(m['genus'])} |" for v, m in d.items()]
    L += ["\nNotes: the new species' training pictures come from the same camera sites as their test pictures "
          "(ENA24 has one site; Kruger items were split by sequence), so the new-species and real-world numbers for "
          "those species are in-domain. The real-world items themselves were never used for training."]
    (OUT / "v4_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
