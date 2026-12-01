import sys

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

import foundation as F
from common import FEATS_FM, load_splits, seq_crops

if __name__ == "__main__":
    part = sys.argv[1]
    FEATS_FM.mkdir(exist_ok=True)
    splits, _ = load_splits()
    seqs = [s for split in splits.values() for s, _ in split]
    for seq_id in tqdm(seqs, mininterval=30):
        out = FEATS_FM / f"{seq_id}.{part}.npz"
        if out.exists():
            continue
        crops = [Image.open(p).convert("RGB") for p in seq_crops(seq_id)]
        flips = [ImageOps.mirror(c) for c in crops]
        if part == "sn":
            probs, emb = F.speciesnet(crops)
            np.savez(out, emb=emb.astype(np.float16), emb_flip=F.speciesnet(flips)[1].astype(np.float16),
                     probs=probs.astype(np.float16))
        else:
            np.savez(out, emb=F.bioclip_embed(crops).astype(np.float16),
                     emb_flip=F.bioclip_embed(flips).astype(np.float16))
    print(f"saved {part} features for {len(seqs)} sequences")
