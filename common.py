import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).parent
DATA = ROOT / "data"
FRAMES = DATA / "frames"
INDEX = DATA / "index.csv"
SPLITS = DATA / "splits.csv"
FEATS = DATA / "features"
MODELS = ROOT / "models"
OUT = ROOT / "outputs"

SEED = 42
MAX_FRAMES = 16
IMG_SIZE = 224
FEAT_DIM = 2048
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


SPLITS_V4 = DATA / "splits_v4.csv"


def load_splits(path=SPLITS):
    rows = read_csv(path)
    classes = sorted({r["label"] for r in rows})
    idx = {c: i for i, c in enumerate(classes)}
    out = {"train": [], "val": [], "test": []}
    for r in rows:
        out[r["split"]].append((r["seq_id"], idx[r["label"]]))
    return out, classes


def seq_frames(seq_id):
    return sorted((FRAMES / seq_id).glob("*.jpg"))


import torch.nn as nn
from torchvision import models, transforms


BACKBONE = "convnext_base.fb_in22k"


class FrameCNN(nn.Module):

    def __init__(self, n_classes, pretrained=True):
        super().__init__()
        import timm

        self.net = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0)
        self.frozen = [self.net.stem, *self.net.stages[:3]]
        for part in self.frozen:
            for p in part.parameters():
                p.requires_grad = False
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(1024, n_classes)

    def trainable_backbone(self):
        return list(self.net.stages[3].parameters()) + list(self.net.head.parameters())

    def train(self, mode=True):
        super().train(mode)
        for part in self.frozen:
            part.eval()
        return self

    def features(self, x):
        with torch.no_grad():
            for part in self.frozen:
                x = part(x)
        x = self.net.norm_pre(self.net.stages[3](x))
        return self.net.forward_head(x, pre_logits=True)

    def forward(self, x):
        return self.fc(self.drop(self.features(x)))


class SeqLSTM(nn.Module):

    def __init__(self, n_classes, feat_dim=FEAT_DIM, hidden=256, dropout=0.5):
        super().__init__()
        self.norm = nn.LayerNorm(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(feat_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(self.drop(self.norm(x)), lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.fc(self.drop(h[-1]))


EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def describe(model, full_imgs, crop_imgs, dev, flip=False):
    tf = (lambda im: EVAL_TF(im).flip(-1)) if flip else EVAL_TF
    with torch.no_grad():
        f_full = model.features(torch.stack([tf(im) for im in full_imgs]).to(dev))
        f_crop = model.features(torch.stack([tf(im) for im in crop_imgs]).to(dev))
        probs = (model.fc(f_full).softmax(1) + model.fc(f_crop).softmax(1)) / 2
    return torch.cat([f_full, f_crop], 1), probs


CROPS = DATA / "crops"
BOXES = DATA / "boxes.csv"


def motion_boxes(frames):
    import cv2

    small = [cv2.resize(f, (384, round(384 * f.shape[0] / f.shape[1]))) for f in frames]
    grey = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32) for f in small]
    background = np.median(grey, axis=0)
    H, W = background.shape
    out = []
    for g in grey:
        diff = np.abs(g - background)
        diff -= np.median(diff)
        diff[: H // 12] = diff[-(H // 12):] = 0
        mask = (diff > max(15, diff.mean() + 3 * diff.std())).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            out.append(None)
            continue
        x, y, w, h, area = stats[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])]
        if area <= 60:
            out.append(None)
            continue
        cx, cy, r = x + w / 2, y + h / 2, max(48, 0.7 * max(w, h))
        out.append((max(0, cx - r) / W, max(0, cy - r) / H, min(W, cx + r) / W, min(H, cy + r) / H))
    return out


def crop_view(img, box):
    if box is not None:
        w, h = img.size
        img = img.crop((round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h)))
    return img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)


def animal_frames():
    out = {}
    for r in read_csv(BOXES):
        if r["source"] == "detector":
            out.setdefault(r["seq_id"], set()).add(r["frame"])
    return out


def seq_crops(seq_id):
    return sorted((CROPS / seq_id).glob("*.jpg"))


FEATS_FM = DATA / "features_fm"
FEATURE_SETS = {"convnext": ["convnext"], "sn": ["sn"], "bc": ["bc"], "sn+bc": ["sn", "bc"],
                "all": ["convnext", "sn", "bc"]}
PART_DIM = {"convnext": FEAT_DIM, "sn": 1280, "bc": 768}


def feat_dim(kind):
    return sum(PART_DIM[p] for p in FEATURE_SETS[kind])


def seq_features(seq_id, kind):
    normal, mirrored = [], []
    for part in FEATURE_SETS[kind]:
        if part == "convnext":
            d = np.load(FEATS / f"{seq_id}.npz")
            normal.append(d["feats"]), mirrored.append(d["feats_flip"])
        else:
            d = np.load(FEATS_FM / f"{seq_id}.{part}.npz")
            normal.append(d["emb"]), mirrored.append(d["emb_flip"])
    return np.concatenate(normal, 1).astype(np.float32), np.concatenate(mirrored, 1).astype(np.float32)
