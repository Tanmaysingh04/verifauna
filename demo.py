import gc
import io
import sys
import tempfile
import uuid
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import requests
import torch
from PIL import Image

import foundation as F
import fuzzy_decide as FZ
import pipeline as P
from common import (BOXES, DATA, INDEX, MAX_FRAMES, MODELS, ROOT, SPLITS_V4, FrameCNN, crop_view, describe, device,
                    load_splits, motion_boxes, read_csv, seq_crops, seq_frames)

DEV = device()
V4 = (MODELS / "lstm_v4_convnext.pt").exists()
LSTM = P.load_lstm("convnext", dev=DEV, v4=V4)
CLASSES = LSTM.classes
SCI = F.SCI
VIDEO = (".mp4", ".mov", ".avi", ".m4v", ".mkv", ".webm")
AREA = {"Missouri": "Missouri Camera Traps · Panama & Netherlands", "ENA24": "ENA24 · Eastern North America",
        "Snapshot Kruger": "Kruger National Park · South Africa"}


@lru_cache(None)
def cnn():
    ckpt = torch.load(MODELS / "cnn.pt", map_location=DEV)
    m = FrameCNN(ckpt["state"]["fc.weight"].shape[0], pretrained=False).to(DEV).eval()
    m.load_state_dict(ckpt["state"])
    return m


def free_memory():
    gc.collect()
    if DEV.type == "mps":
        torch.mps.empty_cache()


def nice(name):
    return name.replace("_", " ").replace("spec", "").strip().capitalize()


def even(seq, n=MAX_FRAMES):
    return seq if len(seq) <= n else [seq[i] for i in np.linspace(0, len(seq) - 1, n).round().astype(int)]


def video_frames(path):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    out = []
    for i in even(list(range(total))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if ok:
            out.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    return out


def specialist(full, crops):
    feats = describe(cnn(), full, crops, DEV)[0].float()
    one = torch.tensor([1])
    with torch.no_grad():
        belief = torch.stack([LSTM(feats[None, :t], torch.tensor([t])).softmax(1)[0] for t in range(1, len(full) + 1)])
        alone = torch.stack([LSTM(feats[None, t:t + 1], one).softmax(1)[0] for t in range(len(full))])
    return alone.cpu().numpy(), belief.cpu().numpy()


def analyse(full, crops, boxes, sources, animal, person, vehicle):
    alone, belief = specialist(full, crops)
    final = belief[-1]
    order = np.argsort(-final)
    top = int(order[0])
    x = {"animal": float(animal.max()), "conf": float(final[top]), "margin": float(final[top] - final[order[1]]),
         "agree": float((alone.argmax(1) == top).mean())}
    d = FZ.decide(x, float(person.max()), float(vehicle.max()))
    v = d["verdict"]
    title = {"known": nice(CLASSES[top]), "empty": "No animal", "person": "Person", "vehicle": "Vehicle",
             "unsure": "Not sure"}[v]
    return {
        "verdict": v, "title": title, "scientific": SCI.get(CLASSES[top], "") if v == "known" else "",
        "best": nice(CLASSES[top]), "trust": d["trust"], "n_classes": len(CLASSES),
        "support": d["support"], "rules": [{"w": w, "why": why, "out": out} for w, why, out in d["rules"]],
        "inputs": x,
        "opinions": {"ours": [{"name": nice(CLASSES[j]), "sci": SCI.get(CLASSES[j], ""), "p": float(final[j])} for j in order[:5]]},
        "frames": [{"box": b, "source": s, "det": float(a), "guess": nice(CLASSES[int(fp.argmax())]),
                    "guess_p": float(fp.max()), "belief": nice(CLASSES[int(bl.argmax())]),
                    "belief_p": float(bl.max()), "final_p": float(bl[top])}
                   for b, s, a, fp, bl in zip(boxes, sources, animal, alone, belief)],
    }


def predict_images(full):
    full = even(full)
    try:
        boxes, exact, sources, animal, person, vehicle = P.find_animals(full)
    except FileNotFoundError:
        motion = motion_boxes([cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR) for im in full]) if len(full) > 1 else [None] * len(full)
        boxes = exact = [tuple(b) if b else None for b in motion]
        sources = ["motion" if b else "none" for b in boxes]
        animal = np.array([0.7 if b else 0.5 for b in boxes]); person = vehicle = np.zeros(len(full))
    crops = [crop_view(im, b) for im, b in zip(full, boxes)]
    return full, analyse(full, crops, [list(b) if b else None for b in exact], sources, animal, person, vehicle)


@lru_cache(None)
def stored_boxes():
    rows = read_csv(BOXES) + read_csv(DATA / "boxes_more.csv")
    return {(r["seq_id"], r["frame"]): r for r in rows}


def predict_stored(seq_id):
    frames, saved = seq_frames(seq_id), stored_boxes()
    rows = [saved.get((seq_id, p.stem), {}) for p in frames]
    boxes = [[float(r[k]) for k in ("tx0", "ty0", "tx1", "ty1")] if r.get("tx0") else None for r in rows]
    animal = np.array([float(r.get("confidence") or 0) if r.get("source") == "detector" else 0.0 for r in rows])
    zeros = np.zeros(len(frames))
    return analyse([Image.open(p).convert("RGB") for p in frames], [Image.open(p).convert("RGB") for p in seq_crops(seq_id)],
                   boxes, [r.get("source", "none") for r in rows], animal, zeros, zeros)


def mark(d, truth):
    if truth is None:
        return None
    if truth == "empty":
        return {"ok": d["verdict"] == "empty", "honest": d["verdict"] == "unsure"}
    known = truth in CLASSES
    return {"ok": d["verdict"] == "known" and d["title"] == nice(truth), "honest": d["verdict"] == "unsure" or (not known and d["verdict"] != "known")}


def web(open_browser=True, port=7860):
    import threading
    import webbrowser

    import uvicorn
    from fastapi import FastAPI, File, UploadFile
    from fastapi.responses import FileResponse, Response

    app = FastAPI()
    sp = [r for r in read_csv(SPLITS_V4) if r["split"] == "test" and (V4 or r["dataset"] == "Missouri")
          and seq_frames(r["seq_id"])]  # a fresh clone has no dataset frames: upload-only mode
    test = {r["seq_id"]: r for r in sp}
    wild_csv = DATA / "wild" / "wild.csv"
    wild = {r["item"]: r for r in read_csv(wild_csv) if r["split"] == "test"} if wild_csv.exists() else {}
    source = {(r["seq_id"], r["frame_num"].zfill(4)): r["source_file"] for r in read_csv(INDEX)}
    display = DATA / "display"
    uploads = {}

    def jpeg(im, width=1280):
        im = im.copy()
        im.thumbnail((width, width))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        return buf.getvalue()

    def wild_truth(r):
        if r["kind"] != "animal":
            return "empty"
        t = r["truth"].replace("lionfemale", "lion").lower().replace(" ", "_")
        alias = {"dog": "domestic_dog", "chicken": "domestic_chicken", "cat": "domestic_cat", "domestic_cat": "domestic_cat"}
        t = alias.get(t, t)
        return next((c for c in CLASSES if c == t or c.endswith("_" + t) or t.endswith("_" + c)), t)

    @app.get("/")
    def page():
        return FileResponse(ROOT / "ui.html", headers={"Cache-Control": "no-cache"})

    @app.get("/assets/{name}")
    def asset(name: str):
        return FileResponse(ROOT / "assets" / Path(name).name, headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/sequences")
    def sequences():
        ours = [{"id": s, "set": AREA[r["dataset"]] + " · test", "label": nice(r["label"])}
                for s, r in sorted(test.items(), key=lambda kv: (kv[1]["dataset"] != "Snapshot Kruger", kv[1]["dataset"], kv[1]["label"], kv[0]))]
        rw = [{"id": k, "set": "Real world · never used in training", "label": nice(r["truth"].replace("lionfemale", "lion")) if r["kind"] == "animal" else "Empty"}
              for k, r in sorted(wild.items(), key=lambda kv: kv[1]["truth"])]
        return ours + rw

    @app.get("/api/predict/{seq_id}")
    def predict(seq_id: str):
        if seq_id in wild:
            files = sorted((DATA / "wild" / seq_id).glob("*.jpg"))
            _, d = predict_images([Image.open(p).convert("RGB") for p in files])
            urls = [f"/wild/{seq_id}/{p.stem}" for p in files]
            truth = wild_truth(wild[seq_id])
            d["true"] = "No animal" if truth == "empty" else nice(truth) + ("" if truth in CLASSES else "  (not one of our species)")
        else:
            d = predict_stored(seq_id)
            truth = test[seq_id]["label"]
            d["true"] = f"{nice(truth)}  ({SCI.get(truth, '')})"
            more = DATA / "more" / seq_id
            urls = [f"/more/{seq_id}/{p.stem}" for p in sorted(more.glob("*.jpg"))] if more.exists() \
                else [f"/frame/{seq_id}/{p.stem}" for p in seq_frames(seq_id)]
            d["thumbs"] = [f"/thumb/{seq_id}/{p.stem}" for p in seq_frames(seq_id)]
        d["correct"], d["seq_id"] = mark(d, truth), seq_id
        for f, u, t in zip(d["frames"], urls, d.get("thumbs", urls)):
            f["img"], f["thumb"] = u, t
        free_memory()
        return d

    @app.get("/api/results")
    def results():
        import json
        path = ROOT / "outputs" / "metrics_own.json"
        return json.loads(path.read_text().replace("NaN", "null")) if path.exists() else {}

    @app.get("/outputs/{name}")
    def output_file(name: str):
        return FileResponse(ROOT / "outputs" / Path(name).name)

    @app.get("/more/{item}/{name}")
    def more_frame(item: str, name: str):
        return FileResponse(DATA / "more" / Path(item).name / f"{Path(name).name}.jpg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/wild/{item}/{name}")
    def wild_frame(item: str, name: str):
        return FileResponse(DATA / "wild" / Path(item).name / f"{Path(name).name}.jpg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/frame/{seq_id}/{name}")
    def frame(seq_id: str, name: str):
        cached = display / seq_id / f"{name}.jpg"
        if not cached.exists() and (seq_id, name) in source:
            try:
                r = requests.get("https://storage.googleapis.com/public-datasets-lila/missouricameratraps/images/"
                                 + source[(seq_id, name)], timeout=6)
                r.raise_for_status()
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(jpeg(Image.open(io.BytesIO(r.content)).convert("RGB")))
            except Exception:
                pass
        path = cached if cached.exists() else DATA / "frames" / seq_id / f"{name}.jpg"
        return FileResponse(path, headers={"Cache-Control": "max-age=3600"})

    @app.get("/thumb/{seq_id}/{name}")
    def thumb(seq_id: str, name: str):
        return FileResponse(DATA / "frames" / Path(seq_id).name / f"{Path(name).name}.jpg", headers={"Cache-Control": "max-age=3600"})

    @app.post("/api/upload")
    async def upload(files: list[UploadFile] = File(...)):
        files = sorted(files, key=lambda f: f.filename)
        full = []
        for f in files:
            raw = await f.read()
            if Path(f.filename).suffix.lower() in VIDEO:
                with tempfile.NamedTemporaryFile(suffix=Path(f.filename).suffix) as tmp:
                    tmp.write(raw)
                    tmp.flush()
                    full += video_frames(tmp.name)
            else:
                full.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        if not full:
            return Response("no readable pictures", status_code=400)
        full, d = predict_images(full)
        token = uuid.uuid4().hex
        uploads.clear()
        uploads[token] = [jpeg(im) for im in full]
        for k, f in enumerate(d["frames"]):
            f["img"] = f["thumb"] = f"/upload/{token}/{k}"
        d["seq_id"], d["true"], d["correct"] = None, None, None
        free_memory()
        return d

    @app.get("/upload/{token}/{i}")
    def uploaded(token: str, i: int):
        return Response(uploads[token][i], media_type="image/jpeg")

    if not (MODELS / "cnn.pt").exists():
        sys.exit("models/cnn.pt is missing: download it from the repository's Releases page (see README)")
    print(f"loading MegaDetector + our CNN + LSTM ({len(CLASSES)} species) ...", flush=True)
    cnn()
    try:
        F.detect(Image.new("RGB", (64, 64)))
    except FileNotFoundError:
        print("MegaDetector weights not found: uploads use motion boxes", flush=True)
    url = f"http://127.0.0.1:{port}"
    print(f"Demo page: {url}   (press Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        p = Path(args[0])
        if p.suffix.lower() in VIDEO:
            imgs = video_frames(p)
        elif p.is_dir():
            imgs = [Image.open(x).convert("RGB") for x in sorted(p.iterdir()) if x.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
        else:
            imgs = [Image.open(p).convert("RGB")]
        _, d = predict_images(imgs)
        print(f"\n{d['verdict'].upper()}: {d['title']} {('(' + d['scientific'] + ')') if d['scientific'] else ''}  trust {d['trust']}/100")
        print("  our model: " + ", ".join(f"{o['name']} {o['p']:.0%}" for o in d["opinions"]["ours"][:3]))
        print("  why: " + " | ".join(r["why"] for r in d["rules"][:3]))
    else:
        web(open_browser="--no-browser" not in sys.argv)
