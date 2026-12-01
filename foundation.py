import glob
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import MODELS, device

SN_DIR = Path.home() / ".cache/kagglehub/models/google/speciesnet/pyTorch/v4.0.3a/1"
BIOCLIP = "hf-hub:imageomics/bioclip-2"
VERT_FILE = MODELS / "bioclip_vertebrates.npz"
VERT_CLASSES = ("Mammalia", "Aves", "Squamata", "Testudines", "Crocodylia", "Amphibia")

OURS = [("coiban_agouti", "species", "dasyprocta coibae"), ("agouti", "genus", "dasyprocta"),
        ("great_tinamou", "family", "tinamidae"), ("collared_peccary", "family", "tayassuidae"),
        ("virginia_opossum", "species", "didelphis virginiana"), ("common_opossum", "genus", "didelphis"),
        ("european_hare", "species", "lepus europaeus"), ("african_hare", "genus", "lepus"),
        ("european_hare", "genus", "lepus"), ("mouflon", "genus", "ovis"),
        ("ocelot", "species", "leopardus pardalis"), ("paca", "genus", "cuniculus"),
        ("red_brocket_deer", "genus", "mazama"), ("red_deer", "genus", "cervus"), ("red_fox", "genus", "vulpes"),
        ("eastern_gray_squirrel", "species", "sciurus carolinensis"), ("eastern_fox_squirrel", "species", "sciurus niger"),
        ("red_squirrel", "genus", "sciurus"), ("roe_deer", "genus", "capreolus"), ("spiny_rat", "family", "echimyidae"),
        ("white-nosed_coati", "genus", "nasua"), ("white_tailed_deer", "genus", "odocoileus"),
        ("wild_boar", "genus", "sus"), ("wood_mouse", "genus", "apodemus"),
        ("american_black_bear", "species", "ursus americanus"), ("domestic_dog", "species", "canis familiaris"),
        ("coyote", "species", "canis latrans"), ("grey_fox", "genus", "urocyon"), ("domestic_cat", "species", "felis catus"),
        ("bobcat", "species", "lynx rufus"), ("horse", "species", "equus caballus"),
        ("eastern_cottontail", "genus", "sylvilagus"), ("eastern_chipmunk", "genus", "tamias"),
        ("striped_skunk", "genus", "mephitis"), ("northern_raccoon", "genus", "procyon"), ("woodchuck", "species", "marmota monax"),
        ("american_crow", "genus", "corvus"), ("wild_turkey", "genus", "meleagris"), ("domestic_chicken", "genus", "gallus"),
        ("impala", "genus", "aepyceros"), ("african_elephant", "genus", "loxodonta"), ("plains_zebra", "species", "equus quagga"),
        ("african_buffalo", "genus", "syncerus"), ("giraffe", "genus", "giraffa"), ("spotted_hyena", "genus", "crocuta"),
        ("hippopotamus", "genus", "hippopotamus"), ("greater_kudu", "species", "tragelaphus strepsiceros"),
        ("warthog", "genus", "phacochoerus"), ("waterbuck", "species", "kobus ellipsiprymnus"),
        ("chacma_baboon", "genus", "papio"), ("steenbok", "genus", "raphicerus"), ("blue_wildebeest", "genus", "connochaetes"),
        ("dik_dik", "genus", "madoqua"),
        ("bird_spec", "class", "aves")]
RANKS = ("class", "order", "family", "genus", "species")
SCI = {"agouti": "Dasyprocta punctata", "bird_spec": "Aves", "coiban_agouti": "Dasyprocta coibae",
       "collared_peccary": "Pecari tajacu", "common_opossum": "Didelphis marsupialis", "european_hare": "Lepus europaeus",
       "great_tinamou": "Tinamus major", "mouflon": "Ovis orientalis", "ocelot": "Leopardus pardalis",
       "paca": "Cuniculus paca", "red_brocket_deer": "Mazama temama", "red_deer": "Cervus elaphus",
       "red_fox": "Vulpes vulpes", "red_squirrel": "Sciurus vulgaris", "roe_deer": "Capreolus capreolus",
       "spiny_rat": "Proechimys semispinosus", "white-nosed_coati": "Nasua narica",
       "white_tailed_deer": "Odocoileus virginianus", "wild_boar": "Sus scrofa", "wood_mouse": "Apodemus sylvaticus",
       "american_black_bear": "Ursus americanus", "domestic_dog": "Canis familiaris", "coyote": "Canis latrans",
       "grey_fox": "Urocyon cinereoargenteus", "domestic_cat": "Felis catus", "bobcat": "Lynx rufus",
       "horse": "Equus caballus", "eastern_cottontail": "Sylvilagus floridanus", "eastern_chipmunk": "Tamias striatus",
       "striped_skunk": "Mephitis mephitis", "northern_raccoon": "Procyon lotor", "woodchuck": "Marmota monax",
       "american_crow": "Corvus brachyrhynchos", "wild_turkey": "Meleagris gallopavo", "domestic_chicken": "Gallus gallus",
       "virginia_opossum": "Didelphis virginiana", "eastern_gray_squirrel": "Sciurus carolinensis",
       "eastern_fox_squirrel": "Sciurus niger", "impala": "Aepyceros melampus", "african_elephant": "Loxodonta africana",
       "plains_zebra": "Equus quagga", "african_buffalo": "Syncerus caffer", "giraffe": "Giraffa camelopardalis",
       "spotted_hyena": "Crocuta crocuta", "hippopotamus": "Hippopotamus amphibius", "african_hare": "Lepus saxatilis",
       "greater_kudu": "Tragelaphus strepsiceros", "warthog": "Phacochoerus africanus", "waterbuck": "Kobus ellipsiprymnus",
       "chacma_baboon": "Papio ursinus", "steenbok": "Raphicerus campestris", "blue_wildebeest": "Connochaetes taurinus",
       "dik_dik": "Madoqua kirkii"}


@lru_cache(None)
def _detector():
    checkpoint = torch.load(SN_DIR / "https___github.com_agentmorris_MegaDetector_releases_download_v5.0_md_v5a.0.1.pt",
                            map_location="cpu", weights_only=False)
    dev = device()
    model = checkpoint["model"].float().eval()
    if dev.type != "cpu":
        model = model.half()
    for m in model.modules():
        if isinstance(m, torch.nn.Upsample) and not hasattr(m, "recompute_scale_factor"):
            m.recompute_scale_factor = None
    return model.to(dev), dev


DET_LABELS = {0: "animal", 1: "human", 2: "vehicle"}


def detect(img, min_conf=0.1):
    from yolov5.utils.augmentations import letterbox
    from yolov5.utils.general import non_max_suppression, scale_boxes
    model, dev = _detector()
    arr = letterbox(np.asarray(img.convert("RGB")), new_shape=1280, stride=64, auto=True)[0]
    x = torch.from_numpy(arr / 255).permute(2, 0, 1)[None].to(dev, next(model.parameters()).dtype)
    with torch.no_grad():
        pred = model(x, augment=False)[0].float().cpu()
    det = non_max_suppression(pred, conf_thres=min_conf)[0]
    if not len(det):
        return []
    det[:, :4] = scale_boxes(x.shape[2:], det[:, :4], (img.height, img.width)).round()
    w, h = img.width, img.height
    out = [{"label": DET_LABELS.get(int(c), "animal"), "conf": float(conf),
            "box": (float(x0) / w, float(y0) / h, float(x1) / w, float(y1) / h)} for x0, y0, x1, y1, conf, c in det.tolist()]
    return sorted(out, key=lambda r: -r["conf"])


def square_box(box, img, margin=0.15):
    w, h = img.size
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * (0.5 + margin)
    return max(0, cx - r) / w, max(0, cy - r) / h, min(w, cx + r) / w, min(h, cy + r) / h


@lru_cache(None)
def _speciesnet():
    model = torch.load(next(SN_DIR.glob("always_crop_*.pt")), map_location="cpu", weights_only=False).eval()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(dev)
    store = {}
    pool = model.get_submodule("SpeciesNet/efficientnetv2-m/avg_pool/Mean_Squeeze__3825")
    pool.register_forward_hook(lambda m, i, o: store.__setitem__("emb", o))
    labels = []
    for line in open(next(SN_DIR.glob("*.labels.*.txt")), encoding="utf-8"):
        _, cls, order, family, genus, species, common = line.rstrip("\n").split(";")
        labels.append({"class": cls, "order": order, "family": family, "genus": genus,
                       "species": f"{genus} {species}" if species else "", "common": common})
    return model, dev, store, labels


def sn_labels():
    return _speciesnet()[3]


@lru_cache(None)
def sn_non_animal():
    lab = sn_labels()
    blank = [i for i, l in enumerate(lab) if l["common"] == "blank"]
    rest = [i for i, l in enumerate(lab) if l["common"] in ("human", "vehicle", "animal") or not l["class"]]
    return {"blank": np.array(blank), "all": np.array(sorted(set(blank + rest)))}


def speciesnet(crops, batch=8):
    model, dev, store, _ = _speciesnet()
    probs, embs = [], []
    for i in range(0, len(crops), batch):
        x = np.stack([np.asarray(c.convert("RGB").resize((480, 480), Image.BILINEAR), np.float32) / 255
                      for c in crops[i:i + batch]])
        with torch.no_grad():
            logits = model(torch.from_numpy(x).to(dev))
        probs.append(logits.softmax(1).cpu().numpy())
        embs.append(store["emb"].cpu().numpy())
    return np.concatenate(probs), np.concatenate(embs)


def to_ours(labels, classes):
    m = np.zeros((len(labels), len(classes)), np.float32)
    rules = [r for r in OURS if r[0] in classes]
    for i, lab in enumerate(labels):
        for ours, rank, value in rules:
            if lab[rank] == value:
                m[i, classes.index(ours)] = 1
                break
    return m


@lru_cache(None)
def sn_to_ours(classes):
    return to_ours(sn_labels(), list(classes))


@lru_cache(None)
def bc_to_ours(classes):
    return to_ours(vertebrates()[1], list(classes))


def sn_name(i):
    lab = sn_labels()[i]
    return lab["common"].capitalize(), lab["species"].capitalize() or lab["genus"].capitalize() or lab["family"].capitalize()


def rollup(p, labels, threshold=0.65):
    best = int(p.argmax())
    if p[best] >= threshold:
        return {"rank": "species", "name": labels[best]["species"] or labels[best]["common"], "p": float(p[best]), "idx": best}
    for rank in ("genus", "family", "order", "class"):
        sums = {}
        for i in np.argsort(-p)[:200]:
            key = labels[i][rank]
            if key:
                sums[key] = sums.get(key, 0) + float(p[i])
        if sums:
            key, val = max(sums.items(), key=lambda kv: kv[1])
            if val >= threshold:
                return {"rank": rank, "name": key, "p": val, "idx": best}
    return {"rank": "none", "name": "", "p": float(p[best]), "idx": best}


@lru_cache(None)
def _geofence():
    return json.loads(next(SN_DIR.glob("geofence_*.json")).read_text())


def _geo_key(lab, upto="species"):
    parts = [lab["class"], lab["order"], lab["family"], lab["genus"],
             lab["species"].split()[-1] if lab["species"] and upto == "species" else ""]
    if upto in ("genus", "family"):
        parts[4] = ""
    if upto == "family":
        parts[3] = ""
    return ";".join(parts)


def _geo_ok(rule, country):
    allow, block = rule.get("allow"), rule.get("block")
    if allow and country not in allow:
        return False
    if block and country in block and not block[country]:
        return False
    return True


def geo_allowed(lab, country):
    g = _geofence()
    for upto in ("species", "genus", "family"):
        key = _geo_key(lab, upto)
        if key in g:
            return _geo_ok(g[key], country)
    return True


@lru_cache(None)
def allowed(kind, country):
    labels = sn_labels() if kind == "sn" else vertebrates()[1]
    return np.array([1.0 if (not lab["class"] or geo_allowed(lab, country)) else 0.0 for lab in labels], np.float32)


@lru_cache(None)
def allowed_ours(classes, country):
    out = []
    for c in classes:
        sci = SCI.get(c, "").lower()
        lab = next((l for l in sn_labels() if l["species"] == sci), None) if " " in sci else None
        out.append(1.0 if lab is None or geo_allowed(lab, country) else 0.0)
    return np.array(out, np.float32)


COUNTRIES = {"": "Anywhere", "IND": "India", "ZAF": "South Africa", "KEN": "Kenya", "TZA": "Tanzania",
             "BWA": "Botswana", "USA": "United States", "CAN": "Canada", "MEX": "Mexico", "PAN": "Panama",
             "BRA": "Brazil", "NLD": "Netherlands", "GBR": "United Kingdom", "DEU": "Germany", "AUS": "Australia",
             "IDN": "Indonesia", "NPL": "Nepal", "CHN": "China"}


@lru_cache(None)
def _bioclip():
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(BIOCLIP)
    dev = device()
    if dev.type != "cpu":
        model = model.half()
    model = model.to(dev).eval()
    return model, preprocess, open_clip.get_tokenizer(BIOCLIP), dev


def bioclip_embed(crops, batch=16):
    model, pre, _, dev = _bioclip()
    dtype = next(model.parameters()).dtype
    out = []
    for i in range(0, len(crops), batch):
        with torch.no_grad():
            f = model.encode_image(torch.stack([pre(c.convert("RGB")) for c in crops[i:i + batch]]).to(dev, dtype))
        out.append(torch.nn.functional.normalize(f, dim=-1).float().cpu().numpy())
    return np.concatenate(out)


def build_vertebrates(batch=256):
    from huggingface_hub import hf_hub_download
    names = json.load(open(hf_hub_download("imageomics/TreeOfLife-200M", "embeddings/txt_emb_species.json",
                                           repo_type="dataset")))
    rows = [(t, c) for t, c in names if t[0] == "Animalia" and t[1] == "Chordata" and t[2] in VERT_CLASSES and t[6]]
    model, _, tok, dev = _bioclip()
    texts = [f"a photo of {' '.join(t)}" + (f" with common name {c}." if c else ".") for t, c in rows]
    embs = []
    for i in range(0, len(texts), batch):
        with torch.no_grad():
            f = model.encode_text(tok(texts[i:i + batch]).to(dev))
        embs.append(torch.nn.functional.normalize(f, dim=-1).half().cpu().numpy())
    np.savez_compressed(VERT_FILE, emb=np.concatenate(embs), tax=np.array([t[2:] for t, _ in rows]),
                        common=np.array([c for _, c in rows]))
    return len(rows)


@lru_cache(None)
def vertebrates():
    d = np.load(VERT_FILE)
    labels = [{"class": str(t[0]).lower(), "order": str(t[1]).lower(), "family": str(t[2]).lower(),
               "genus": str(t[3]).lower(), "species": f"{t[3]} {t[4]}".lower(), "common": str(c)}
              for t, c in zip(d["tax"], d["common"])]
    return torch.from_numpy(d["emb"].astype(np.float32)), labels


def bioclip_probs(img_emb, temperature=100.0):
    txt, _ = vertebrates()
    return (torch.from_numpy(img_emb) @ txt.T * temperature).softmax(1).numpy()


if __name__ == "__main__":
    print("land-vertebrate species encoded:", build_vertebrates())
