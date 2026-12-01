import csv
import io
import json
import random
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

from common import DATA, SEED, read_csv

M = DATA / "more"
LILA = "https://storage.googleapis.com/public-datasets-lila/"
ENA_N, KRU_N = 35, 28

ENA = {"American Crow": "american_crow", "American Black Bear": "american_black_bear", "Dog": "domestic_dog",
       "Chicken": "domestic_chicken", "Virginia Opossum": "virginia_opossum", "Horse": "horse",
       "Domestic Cat": "domestic_cat", "Grey Fox": "grey_fox", "Wild Turkey": "wild_turkey", "Coyote": "coyote",
       "Eastern Fox Squirrel": "eastern_fox_squirrel", "Eastern Cottontail": "eastern_cottontail", "Bobcat": "bobcat",
       "Eastern Gray Squirrel": "eastern_gray_squirrel", "Eastern Chipmunk": "eastern_chipmunk",
       "Striped Skunk": "striped_skunk", "Northern Raccoon": "northern_raccoon", "Woodchuck": "woodchuck",
       "Red Fox": "red_fox", "White_Tailed_Deer": "white_tailed_deer"}
KRU = {"impala": "impala", "elephant": "african_elephant", "zebraburchells": "plains_zebra",
       "buffalo": "african_buffalo", "giraffe": "giraffe", "hyenaspotted": "spotted_hyena",
       "hippopotamus": "hippopotamus", "hare": "african_hare", "kudu": "greater_kudu", "warthog": "warthog",
       "waterbuck": "waterbuck", "baboon": "chacma_baboon", "steenbok": "steenbok",
       "wildebeestblue": "blue_wildebeest", "dikdik": "dik_dik"}


def fetch(url, out):
    if out.exists():
        return True
    try:
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        im = Image.open(io.BytesIO(r.content)).convert("RGB")
        im.thumbnail((960, 960))
        out.parent.mkdir(parents=True, exist_ok=True)
        im.save(out, quality=90)
        return True
    except Exception as e:
        print("failed", url, e, flush=True)
        return False


if __name__ == "__main__":
    M.mkdir(parents=True, exist_ok=True)
    held_out = {r["item"] for r in read_csv(DATA / "wild" / "wild.csv")}
    rng = random.Random(SEED)
    rows, jobs = [], []

    e = json.loads((DATA / "wild" / "ena24.json").read_text())
    cat = {c["id"]: c["name"] for c in e["categories"]}
    imgs = {i["id"]: i for i in e["images"]}
    by = defaultdict(set)
    for a in e["annotations"]:
        if cat[a["category_id"]] in ENA and f"ENA_{a['image_id']}" not in held_out:
            by[cat[a["category_id"]]].add(a["image_id"])
    for lab, ids in by.items():
        for i in rng.sample(sorted(ids), min(ENA_N, len(ids))):
            item = f"ENA_{i}"
            rows.append({"item": item, "dataset": "ENA24", "label": ENA[lab]})
            jobs.append((LILA + "ena24/images/" + imgs[i]["file_name"], M / item / "0.jpg"))

    z = zipfile.ZipFile(DATA / "wild" / "SnapshotKruger_S1_v1.0.json.zip")
    k = json.load(z.open(z.namelist()[0]))
    cat = {c["id"]: c["name"] for c in k["categories"]}
    imgs = {i["id"]: i for i in k["images"]}
    labels, files = defaultdict(set), defaultdict(set)
    for a in k["annotations"]:
        im = imgs[a["image_id"]]
        labels[im["seq_id"]].add(cat[a["category_id"]])
        files[im["seq_id"]].add((im["frame_num"], im["file_name"]))
    by = defaultdict(list)
    for s, labs in labels.items():
        item = "KRU_" + s.replace("#", "_")
        if len(labs) == 1 and (lab := next(iter(labs))) in KRU and item not in held_out:
            by[lab].append(s)
    for lab, seqs in by.items():
        for s in rng.sample(sorted(seqs), min(KRU_N, len(seqs))):
            item = "KRU_" + s.replace("#", "_")
            fs = sorted(files[s])
            rows.append({"item": item, "dataset": "Snapshot Kruger", "label": KRU[lab]})
            jobs.append((LILA + "snapshot-safari/KRU/KRU_public/" + fs[len(fs) // 2][1], M / item / "0.jpg"))

    per = defaultdict(list)
    for r in rows:
        per[r["label"]].append(r)
    for group in per.values():
        rng.shuffle(group)
        n = len(group)
        for j, r in enumerate(group):
            r["split"] = "test" if j < round(.15 * n) else "val" if j < round(.30 * n) else "train"
    with open(M / "more.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["item", "dataset", "label", "split"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} items in {len(per)} classes; fetching {len(jobs)} pictures", flush=True)

    with ThreadPoolExecutor(12) as ex:
        ok = list(ex.map(lambda j: fetch(*j), jobs))
    print(f"fetched {sum(ok)} / {len(ok)}", flush=True)
