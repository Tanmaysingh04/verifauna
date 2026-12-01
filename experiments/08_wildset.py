import csv
import io
import json
import random
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

from common import DATA, SEED

W = DATA / "wild"
LILA = "https://storage.googleapis.com/public-datasets-lila/"
PER_CLASS, FRAMES = 6, 2

KRU = {"impala": "aepyceros melampus", "elephant": "loxodonta africana", "zebraburchells": "equus quagga",
       "buffalo": "syncerus caffer", "giraffe": "giraffa camelopardalis", "hyenaspotted": "crocuta crocuta",
       "hippopotamus": "hippopotamus amphibius", "kudu": "tragelaphus strepsiceros",
       "warthog": "phacochoerus africanus", "waterbuck": "kobus ellipsiprymnus", "baboon": "papio ursinus",
       "steenbok": "raphicerus campestris", "wildebeestblue": "connochaetes taurinus",
       "civet": "civettictis civetta", "duikercommongrey": "sylvicapra grimmia", "nyala": "tragelaphus angasii",
       "porcupine": "hystrix africaeaustralis", "lionfemale": "panthera leo", "leopard": "panthera pardus",
       "harespring": "pedetes capensis", "hare": "genus:lepus", "birdother": "class:aves",
       "empty": "empty", "human": "human"}
ENA = {"American Crow": "corvus brachyrhynchos", "American Black Bear": "ursus americanus",
       "Dog": "canis familiaris", "Chicken": "gallus gallus", "Virginia Opossum": "didelphis virginiana",
       "Horse": "equus caballus", "Domestic Cat": "felis catus", "Grey Fox": "urocyon cinereoargenteus",
       "Wild Turkey": "meleagris gallopavo", "Red Fox": "vulpes vulpes", "White_Tailed_Deer": "odocoileus virginianus",
       "Coyote": "canis latrans", "Eastern Fox Squirrel": "sciurus niger", "Eastern Cottontail": "sylvilagus floridanus",
       "Bobcat": "lynx rufus", "Eastern Gray Squirrel": "sciurus carolinensis", "Eastern Chipmunk": "tamias striatus",
       "Striped Skunk": "mephitis mephitis", "Northern Raccoon": "procyon lotor", "Bird": "class:aves",
       "Woodchuck": "marmota monax", "Human": "human", "Vehicle": "vehicle"}


def taxonomy(value):
    import foundation as F
    if value in ("empty", "human", "vehicle"):
        return {"kind": value}
    rank, key = value.split(":") if ":" in value else ("species", value)
    for lab in F.sn_labels():
        if lab[rank] == key:
            t = {r: lab[r] for r in ("class", "order", "family", "genus", "species")}
            for lower in ("order", "family", "genus", "species")[("class", "order", "family", "genus").index(rank) if rank != "species" else 4:]:
                t[lower] = ""
            return {"kind": "animal", **t}
    raise KeyError(value)


def fetch(url, out):
    if out.exists():
        return True
    try:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        im = Image.open(io.BytesIO(r.content)).convert("RGB")
        im.thumbnail((1280, 1280))
        out.parent.mkdir(parents=True, exist_ok=True)
        im.save(out, quality=90)
        return True
    except Exception as e:
        print("failed", url, e)
        return False


def pick(items_by_class, n):
    rng = random.Random(SEED)
    return {c: rng.sample(sorted(v), min(n, len(v))) for c, v in items_by_class.items()}


if __name__ == "__main__":
    W.mkdir(parents=True, exist_ok=True)
    jobs, rows = [], []

    z = zipfile.ZipFile(io.BytesIO(requests.get(LILA + "snapshot-safari/KRU/SnapshotKruger_S1_v1.0.json.zip").content))
    k = json.load(z.open(z.namelist()[0]))
    cat = {c["id"]: c["name"] for c in k["categories"]}
    imgs = {i["id"]: i for i in k["images"]}
    seq_label, seq_files = {}, defaultdict(list)
    for a in k["annotations"]:
        im = imgs[a["image_id"]]
        seq_label.setdefault(im["seq_id"], set()).add(cat[a["category_id"]])
        seq_files[im["seq_id"]].append((im["frame_num"], im["file_name"]))
    by_class = defaultdict(list)
    for s, labs in seq_label.items():
        if len(labs) == 1 and (lab := next(iter(labs))) in KRU:
            by_class[lab].append(s)
    for lab, seqs in pick(by_class, PER_CLASS).items():
        for s in seqs:
            item = "KRU_" + s.replace("#", "_")
            files = sorted(set(seq_files[s]))[:FRAMES]
            for n, (_, f) in enumerate(files):
                jobs.append((LILA + "snapshot-safari/KRU/KRU_public/" + f, W / item / f"{n}.jpg"))
            rows.append({"item": item, "dataset": "Snapshot Kruger", "truth": lab, **taxonomy(KRU[lab])})

    e = requests.get(LILA + "ena24/ena24.json").json()
    cat = {c["id"]: c["name"] for c in e["categories"]}
    imgs = {i["id"]: i for i in e["images"]}
    by_class = defaultdict(list)
    for a in e["annotations"]:
        if cat[a["category_id"]] in ENA:
            by_class[cat[a["category_id"]]].append(a["image_id"])
    for lab, ids in pick({c: set(v) for c, v in by_class.items()}, PER_CLASS).items():
        for i in ids:
            item = f"ENA_{i}"
            jobs.append((LILA + "ena24/images/" + imgs[i]["file_name"], W / item / "0.jpg"))
            rows.append({"item": item, "dataset": "ENA24", "truth": lab, **taxonomy(ENA[lab])})

    m = json.load(open(DATA / "missouri_camera_traps_set1.json"))
    empty_id = next(c["id"] for c in m["categories"] if c["name"] == "empty")
    imgs = {i["id"]: i for i in m["images"]}
    seqs = defaultdict(list)
    for a in m["annotations"]:
        if a["category_id"] == empty_id:
            im = imgs[a["image_id"]]
            seqs[im["seq_id"]].append((im["frame_num"], im["file_name"]))
    for s in pick({"empty": list(seqs)}, 2 * PER_CLASS)["empty"]:
        item = f"MCT_{s}"
        for n, (_, f) in enumerate(sorted(seqs[s])[:FRAMES]):
            jobs.append((LILA + "missouricameratraps/images/" + f, W / item / f"{n}.jpg"))
        rows.append({"item": item, "dataset": "Missouri empty", "truth": "empty", "kind": "empty"})

    print(f"{len(rows)} items, {len(jobs)} pictures to fetch")
    with ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(lambda j: fetch(*j), jobs))
    print(f"fetched {sum(ok)} / {len(ok)}")

    rng, by_truth = random.Random(SEED), defaultdict(list)
    for r in rows:
        if (W / r["item"]).exists():
            by_truth[r["truth"]].append(r)
    out = []
    for group in by_truth.values():
        rng.shuffle(group)
        for n, r in enumerate(group):
            out.append({**r, "split": "val" if n % 2 == 0 else "test"})
    keys = ["item", "dataset", "truth", "kind", "class", "order", "family", "genus", "species", "split"]
    with open(W / "wild.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in keys} for r in out)
    print(f"wild.csv: {len(out)} items ({sum(r['split'] == 'test' for r in out)} test)")
