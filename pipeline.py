import json

import numpy as np
import torch

import foundation as F
import fuzzy_decide
from common import MODELS, SeqLSTM, crop_view, feat_dim, motion_boxes

RANK_W = {"species": 1.0, "genus": .75, "family": .5, "order": .25}
V3 = MODELS / "v3.json"


def config():
    return json.loads(V3.read_text()) if V3.exists() else {"features": "convnext", "w_spec": 0.5}


def model_file(kind, v4=False):
    return MODELS / (f"lstm_v4_{kind}.pt" if v4 else "lstm.pt" if kind == "convnext" else f"lstm_{kind}.pt")


def load_lstm(kind, n_classes=None, dev="cpu", v4=False):
    ckpt = torch.load(model_file(kind, v4), map_location=dev)
    m = SeqLSTM(len(ckpt["classes"]), feat_dim=feat_dim(kind)).to(dev).eval()
    m.load_state_dict(ckpt["state"])
    m.classes = ckpt["classes"]
    return m


def find_animals(imgs):
    boxes, exact, sources, animal, person, vehicle = [], [], [], [], [], []
    for im in imgs:
        dets = F.detect(im)
        best = {k: max((d["conf"] for d in dets if d["label"] == k), default=0.0) for k in ("animal", "human", "vehicle")}
        a = [d for d in dets if d["label"] == "animal" and d["conf"] >= 0.2]
        exact.append(a[0]["box"] if a else None)
        boxes.append(F.square_box(a[0]["box"], im) if a else None)
        sources.append("detector" if a else "none")
        animal.append(best["animal"]), person.append(best["human"]), vehicle.append(best["vehicle"])
    if len(imgs) > 1 and not any(boxes):
        import cv2
        motion = motion_boxes([cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR) for im in imgs])
        boxes = exact = [tuple(b) if b else None for b in motion]
        sources = ["motion" if b else "none" for b in boxes]
    return boxes, exact, sources, np.array(animal), np.array(person), np.array(vehicle)


def exact_crop(im, box):
    if box is None:
        return im
    w, h = im.size
    return im.crop((round(box[0] * w), round(box[1] * h), max(round(box[2] * w), round(box[0] * w) + 2),
                    max(round(box[3] * h), round(box[1] * h) + 2)))


def deepest_match(a, b):
    for rank in ("species", "genus", "family", "order"):
        if a.get(rank) and a.get(rank) == b.get(rank):
            return RANK_W[rank], rank
    return 0.0, None


def opinions(sn_probs, bc_emb, weights, classes, country=None):
    w = weights / weights.sum() if weights.sum() > 0 else np.full(len(weights), 1 / len(weights))
    sn = (sn_probs * w[:, None]).sum(0)
    emb = (bc_emb * w[:, None]).sum(0)
    bc = F.bioclip_probs((emb / np.linalg.norm(emb))[None].astype(np.float32))[0]
    other = F.sn_non_animal()
    sn_animal = sn.copy()
    sn_animal[other["all"]] = 0
    return derive(sn_animal, float(sn[other["blank"]].sum()), bc, classes, country)


def derive(sn_animal, blank, bc, classes, country=None):
    if country:
        sn_animal = sn_animal * F.allowed("sn", country)
        bc = bc * F.allowed("bc", country)
    sn_lab, (_, bc_lab) = F.sn_labels(), F.vertebrates()
    animal_mass = max(0.05, float(sn_animal.sum()) + 1e-9)
    sn20, bc20 = sn_animal @ F.sn_to_ours(tuple(classes)), bc @ F.bc_to_ours(tuple(classes))
    in20 = float((sn20.sum() / animal_mass + bc20.sum()) / 2)
    vote20 = sn20 / max(sn20.sum(), 1e-6) + bc20 / max(bc20.sum(), 1e-6)
    s, b = sn_lab[int(sn_animal.argmax())], bc_lab[int(bc.argmax())]
    agree, rank = deepest_match(s, b)
    return {"sn": sn_animal, "bc": bc, "sn_top": s, "bc_top": b, "sn_p": float(sn_animal.max()), "bc_p": float(bc.max()),
            "blank": blank, "in20": min(1.0, in20), "vote20": vote20 / 2, "agree": agree, "agree_rank": rank,
            "country": country}


def name_of(op):
    s, b = op["sn_top"], op["bc_top"]
    if op["agree_rank"] == "species" or (op["sn_p"] >= 0.9 and s["species"]):
        lab = s if s["species"] else b
        return {"rank": "species", "common": (s["common"] or b["common"]).capitalize(),
                "scientific": lab["species"].capitalize(), "taxon": lab}
    if op["bc_p"] >= 0.9 and b["species"] and op["agree"] >= .5:
        return {"rank": "species", "common": b["common"].capitalize(), "scientific": b["species"].capitalize(), "taxon": b}
    if op["agree_rank"]:
        r = op["agree_rank"]
        return {"rank": r, "common": f"{r.capitalize()} {s[r].capitalize()}", "scientific": s[r].capitalize(),
                "taxon": {k: s[k] for k in ("class", "order", "family", "genus", "species")[:("class", "order", "family", "genus", "species").index(r) + 1]}}
    lab = s if op["sn_p"] >= op["bc_p"] else b
    return {"rank": "species" if lab["species"] else "group", "common": lab["common"].capitalize(),
            "scientific": (lab["species"] or lab["genus"] or lab["family"]).capitalize(), "taxon": lab}


TAX = ("class", "order", "family", "genus", "species")


def full_taxon(rank, value):
    for lab in F.sn_labels():
        if lab[rank] == value:
            return {r: lab[r] for r in TAX[:TAX.index(rank) + 1]}
    return {rank: value}


def class_truth(cls):
    rank, value = next((r, v) for c, r, v in F.OURS if c == cls)
    return {"kind": "animal", **full_taxon(rank, value)}


def answer_taxon(d):
    if d["verdict"] == "known":
        cls = d["known"]["cls"]
        return full_taxon("class", "aves") if cls == "bird_spec" else full_taxon("species", F.SCI[cls].lower())
    if d["verdict"] in ("identified", "partial"):
        return {k: v for k, v in d["open_name"]["taxon"].items() if k in TAX and v}
    return {}


def score(d, truth):
    v = d["verdict"]
    if truth["kind"] != "animal":
        want = {"empty": "empty", "human": "person", "vehicle": "vehicle"}[truth["kind"]]
        return {"ok": v == want, "honest": v in (want, "unsure"), "wrong": v not in (want, "unsure"),
                "species": None, "genus": None, "family": None}
    ans = answer_taxon(d)
    finest = next(r for r in reversed(TAX) if truth.get(r))
    hit = {r: ans.get(r) == truth[r] if truth.get(r) else None for r in ("species", "genus", "family")}
    ok = ans.get(finest) == truth[finest]
    consistent = all(ans.get(r) in ("", None, truth.get(r)) for r in TAX if truth.get(r))
    honest = ok or (v in ("unsure", "partial") and consistent)
    return {"ok": ok, "honest": honest, "wrong": not honest, **hit}


def fuse(spec, op, animal, person, vehicle, classes, w_spec=0.5, unsure_below=45):
    final20 = w_spec * spec + (1 - w_spec) * op["vote20"]
    c = int(final20.argmax())
    x = {"animal": float(animal), "blank": op["blank"], "in20": op["in20"], "spec": float(spec.max()),
         "agree20": float(op["vote20"][int(spec.argmax())]), "open": max(op["sn_p"], op["bc_p"]), "agree": op["agree"]}
    d = fuzzy_decide.decide(x, person=float(person), vehicle=float(vehicle), unsure_below=unsure_below)
    name = name_of(op)
    verdict = d["verdict"]
    if verdict == "open" and d["support"]["known"] >= d["support"]["open"] - 5 and x["agree20"] >= 0.6:
        verdict = "known"
    ours_species = F.SCI[classes[c]].lower()
    if (verdict == "known" and x["spec"] < 0.8 and name["rank"] == "species" and x["open"] >= 0.7
            and name["scientific"].lower() != ours_species):
        verdict = "open"
    if verdict == "open":
        verdict = "identified" if name["rank"] == "species" else "partial"
    return {**d, "verdict": verdict, "inputs": {k: round(v, 3) for k, v in x.items()},
            "known": {"cls": classes[c], "p": float(final20[c])}, "open_name": name}
