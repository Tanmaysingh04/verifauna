import csv
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import train_test_split

from common import INDEX, SEED, SPLITS, read_csv, seq_frames

THRESHOLD = 0.12


def background(seq_id):
    thumbs = [np.asarray(Image.open(p).convert("L").resize((32, 18)), dtype=np.float32) for p in seq_frames(seq_id)]
    v = np.median(thumbs, axis=0).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


if __name__ == "__main__":
    label = {r["seq_id"]: r["label"] for r in read_csv(INDEX)}
    seqs = sorted(label)
    y = np.array([label[s] for s in seqs])

    sig = np.stack([background(s) for s in seqs])
    groups = AgglomerativeClustering(n_clusters=None, distance_threshold=THRESHOLD, metric="cosine",
                                     linkage="average").fit_predict(sig)

    idx = np.arange(len(seqs))
    train, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=SEED)
    split = np.array(["train"] * len(seqs), dtype=object)
    split[val], split[test] = "val", "test"

    with open(SPLITS, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq_id", "label", "split", "scene_group"])
        w.writerows(zip(seqs, y, split, groups))

    sizes = Counter(groups)
    print(f"{len(seqs)} sequences, {len(sizes)} scene groups, largest groups: {sorted(sizes.values())[-5:]}")
    assert len(set(seqs)) == len(seqs), "a sequence appears twice"
    train_groups = set(groups[split == "train"])
    new = sum(g not in train_groups for g in groups[split == "test"])
    print(f"test sequences from a scene group not present in training: {new} of {(split == 'test').sum()}")
    table = defaultdict(Counter)
    for lab, s in zip(y, split):
        table[lab][s] += 1
    print(f"{'species':22s} train  val  test")
    for lab in sorted(table):
        print(f"{lab:22s} {table[lab]['train']:5d} {table[lab]['val']:4d} {table[lab]['test']:5d}")
    print(f"{'TOTAL':22s} {(split == 'train').sum():5d} {(split == 'val').sum():4d} {(split == 'test').sum():5d}")
