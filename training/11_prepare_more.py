import csv

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

import foundation as F
from common import CROPS, DATA, FEATS_FM, FRAMES, SPLITS, SPLITS_V4, crop_view, read_csv

M = DATA / "more"

if __name__ == "__main__":
    rows = [r for r in read_csv(M / "more.csv") if (M / r["item"] / "0.jpg").exists()]
    boxes = []
    for r in tqdm(rows, mininterval=20):
        item = r["item"]
        im = Image.open(M / item / "0.jpg").convert("RGB")
        dets = [d for d in F.detect(im) if d["label"] == "animal" and d["conf"] >= 0.2]
        box = F.square_box(dets[0]["box"], im) if dets else None
        (FRAMES / item).mkdir(parents=True, exist_ok=True), (CROPS / item).mkdir(parents=True, exist_ok=True)
        small = im.copy()
        small.thumbnail((384, 384))
        small.save(FRAMES / item / "0000.jpg", quality=90)
        crop = crop_view(im, box)
        crop.save(CROPS / item / "0000.jpg", quality=92)
        boxes.append({"seq_id": item, "frame": "0000", "source": "detector" if box else "none",
                      "confidence": f"{dets[0]['conf']:.3f}" if dets else "",
                      **{k: f"{v:.4f}" if box else "" for k, v in zip(("tx0", "ty0", "tx1", "ty1"), box or (0, 0, 0, 0))}})
        if not (FEATS_FM / f"{item}.sn.npz").exists():
            flip = ImageOps.mirror(crop)
            probs, emb = F.speciesnet([crop, flip])
            np.savez(FEATS_FM / f"{item}.sn.npz", emb=emb[:1].astype(np.float16), emb_flip=emb[1:].astype(np.float16),
                     probs=probs[:1].astype(np.float16))
            bc = F.bioclip_embed([crop, flip])
            np.savez(FEATS_FM / f"{item}.bc.npz", emb=bc[:1].astype(np.float16), emb_flip=bc[1:].astype(np.float16))

    with open(DATA / "boxes_more.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["seq_id", "frame", "source", "confidence", "tx0", "ty0", "tx1", "ty1"])
        w.writeheader()
        w.writerows(boxes)

    missouri = read_csv(SPLITS)
    with open(SPLITS_V4, "w", newline="") as f:
        w = csv.DictWriter(f, ["seq_id", "label", "split", "dataset"])
        w.writeheader()
        w.writerows({"seq_id": r["seq_id"], "label": r["label"], "split": r["split"], "dataset": "Missouri"} for r in missouri)
        w.writerows({"seq_id": r["item"], "label": r["label"], "split": r["split"], "dataset": r["dataset"]} for r in rows)
    print(f"prepared {len(rows)} new items; {len(set(r['label'] for r in rows))} labels; wrote {SPLITS_V4.name}")
