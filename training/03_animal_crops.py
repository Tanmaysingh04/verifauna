import csv
import io
from concurrent.futures import ThreadPoolExecutor

import json
import zipfile

import cv2
import requests
from PIL import Image
from tqdm import tqdm

from common import BOXES, CROPS, DATA, INDEX, crop_view, motion_boxes, read_csv, seq_frames

BASE = "https://storage.googleapis.com/public-datasets-lila/missouricameratraps/images"
MD_URL = "https://lila.science/public/lila-md-results/missouri-camera-traps_mdv5a.0.0_results.json.zip"
MD_FILE = DATA / "megadetector_v5a_results.json.zip"
MD_THRESHOLD = 0.2


def load_detections():
    if not MD_FILE.exists():
        MD_FILE.write_bytes(requests.get(MD_URL, timeout=120).content)
    z = zipfile.ZipFile(MD_FILE)
    out = {}
    for im in json.loads(z.read(z.namelist()[0]))["images"]:
        animals = [d for d in im.get("detections") or [] if d["category"] == "1" and d["conf"] >= MD_THRESHOLD]
        if animals:
            best = max(animals, key=lambda d: d["conf"])
            out[im["file"]] = (best["bbox"], best["conf"])
    return out


def square(bbox, width=1920, height=1080, margin=1.3, min_side=160):
    x, y, w, h = bbox
    cx, cy = (x + w / 2) * width, (y + h / 2) * height
    r = max(margin * max(w * width, h * height), min_side) / 2
    return (max(0, cx - r) / width, max(0, cy - r) / height, min(width, cx + r) / width, min(height, cy + r) / height)


def fetch(job):
    dst, source_file, box = job
    if dst.exists():
        return True
    try:
        r = requests.get(f"{BASE}/{source_file}", timeout=60)
        r.raise_for_status()
        dst.parent.mkdir(parents=True, exist_ok=True)
        crop_view(Image.open(io.BytesIO(r.content)).convert("RGB"), box).save(dst, quality=90)
        return True
    except Exception as e:
        return f"{source_file}: {type(e).__name__}: {e}"


if __name__ == "__main__":
    source = {(r["seq_id"], int(r["frame_num"])): r["source_file"] for r in read_csv(INDEX)}
    detections = load_detections()
    jobs, rows = [], []
    for seq_id in tqdm(sorted({s for s, _ in source}), desc="boxes", mininterval=30):
        paths = seq_frames(seq_id)
        motion = motion_boxes([cv2.imread(str(p)) for p in paths])
        for p, mbox in zip(paths, motion):
            file = source[(seq_id, int(p.stem))]
            if file in detections:
                (x, y, w, h), conf = detections[file]
                box, how, tight = square((x, y, w, h)), "detector", [x, y, x + w, y + h]
            else:
                box, how, conf, tight = mbox, "motion" if mbox else "none", "", list(mbox) if mbox else [""] * 4
            jobs.append((CROPS / seq_id / p.name, file, box))
            rows.append([seq_id, p.stem] + (list(box) if box else [""] * 4) + [how, conf] + tight)
    with open(BOXES, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq_id", "frame", "x0", "y0", "x1", "y1", "source", "confidence", "tx0", "ty0", "tx1", "ty1"])
        w.writerows(rows)
    how = [r[6] for r in rows]
    print(f"frames: {len(rows)}, detector: {how.count('detector')}, motion: {how.count('motion')}, none: {how.count('none')}")

    with ThreadPoolExecutor(24) as pool:
        failed = [s for s in tqdm(pool.map(fetch, jobs), total=len(jobs), desc="crops", mininterval=30) if s is not True]
    print(f"crops saved: {len(jobs) - len(failed)}, failed: {len(failed)}")
    for f in failed[:20]:
        print("FAILED", f)
