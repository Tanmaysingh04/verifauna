import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

import sys

from common import SPLITS_V4, FEATS, MODELS, FrameCNN, describe, device, load_splits, seq_crops, seq_frames


if __name__ == "__main__":
    dev = device()
    splits, classes = load_splits()
    if "--v4" in sys.argv:
        splits, _ = load_splits(SPLITS_V4)
    model = FrameCNN(len(classes), pretrained=False).to(dev)
    model.load_state_dict(torch.load(MODELS / "cnn.pt", map_location=dev)["state"])
    model.eval()

    FEATS.mkdir(parents=True, exist_ok=True)
    seqs = [s for part in splits.values() for s, _ in part]
    seqs = [s for s in seqs if not (FEATS / f"{s}.npz").exists()]
    for seq_id in tqdm(seqs, mininterval=30):
        full = [Image.open(p).convert("RGB") for p in seq_frames(seq_id)]
        crops = [Image.open(p).convert("RGB") for p in seq_crops(seq_id)]
        feats, probs = describe(model, full, crops, dev)
        mirrored, _ = describe(model, full, crops, dev, flip=True)
        np.savez(FEATS / f"{seq_id}.npz", feats=feats.cpu().numpy().astype(np.float16),
                 feats_flip=mirrored.cpu().numpy().astype(np.float16), probs=probs.cpu().numpy().astype(np.float32))
    print(f"saved features for {len(seqs)} sequences")
