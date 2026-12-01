import argparse
import csv
import io
import json
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from PIL import Image
from tqdm import tqdm

from common import DATA, FRAMES, INDEX, MAX_FRAMES

BASE = "https://storage.googleapis.com/public-datasets-lila/missouricameratraps"
META_URL = f"{BASE}/missouri_camera_traps_set1_1.21.json.zip"
META = DATA / "missouri_camera_traps_set1.json"
STORE_WIDTH = 384


def load_metadata():
    if not META.exists():
        DATA.mkdir(exist_ok=True)
        z = zipfile.ZipFile(io.BytesIO(requests.get(META_URL, timeout=60).content))
        META.write_bytes(z.read(z.namelist()[0]))
    return json.loads(META.read_text())


def pick_frames(meta):
    cats = {c["id"]: c["name"] for c in meta["categories"]}
    labels = defaultdict(set)
    for a in meta["annotations"]:
        labels[a["image_id"]].add(cats[a["category_id"]])
    seqs = defaultdict(list)
    for im in meta["images"]:
        seqs[im["seq_id"]].append(im)

    keep, dropped = [], 0
    for seq_id, ims in sorted(seqs.items()):
        ims = [im for im in ims if labels[im["id"]] != {"empty"}]
        seq_labels = set().union(*(labels[im["id"]] for im in ims)) - {"empty"}
        if len(seq_labels) != 1:
            dropped += 1
            continue
        ims.sort(key=lambda im: im["frame_num"])
        pos = np.unique(np.linspace(0, len(ims) - 1, min(MAX_FRAMES, len(ims))).round().astype(int))
        for p in pos:
            keep.append((seq_id, next(iter(seq_labels)), ims[p]["frame_num"], ims[p]["file_name"]))
    print(f"sequences kept: {len({k[0] for k in keep})}, dropped (mixed labels): {dropped}, frames: {len(keep)}")
    return keep


def fetch(item):
    seq_id, label, frame_num, file_name = item
    dst = FRAMES / seq_id / f"{frame_num:04d}.jpg"
    if dst.exists():
        return item, True
    try:
        r = requests.get(f"{BASE}/images/{file_name}", timeout=60)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        img = img.resize((STORE_WIDTH, round(STORE_WIDTH * img.height / img.width)), Image.BICUBIC)
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, quality=88)
        return item, True
    except Exception as e:
        return item, f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N frames (quick test)")
    args = ap.parse_args()

    items = pick_frames(load_metadata())[: args.limit]
    ok, failed = [], []
    with ThreadPoolExecutor(24) as pool:
        for item, status in tqdm(pool.map(fetch, items), total=len(items), mininterval=30):
            (ok if status is True else failed).append((item, status))

    with open(INDEX, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq_id", "label", "frame_num", "source_file"])
        w.writerows(item for item, _ in ok)
    print(f"downloaded {len(ok)} frames, failed {len(failed)}")
    for item, err in failed[:20]:
        print("FAILED", item[3], err)
