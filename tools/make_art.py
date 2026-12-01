"""Builds every SVG in docs/art/ from the repository's own results and example frames.

    python -m tools.make_art [folder with Poppins-Light.ttf and Poppins-ExtraLight.ttf]

The fonts are only used to turn large type into vector paths, so it looks the same on every machine.
"""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter

import fuzzy_decide as FZ
from common import OUT, ROOT, SPLITS_V4, read_csv

ART = ROOT / "docs" / "art"
BG, BONE, DIM, FAINT, HAIR = "#070908", "#ebe8df", "#858d87", "#4a534d", "#1d231f"
ACC, RED = "#a4e8c1", "#ff5a47"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
FONTS = {}


def nice(name):
    return name.replace("bird_spec", "bird (unspecified)").replace("_", " ")


def text(x, y, s, size=12, fill=DIM, font=MONO, anchor="start", space=0, extra=""):
    s = str(s).replace("&", "&amp;").replace("<", "&lt;")
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" letter-spacing="{space}" {extra}>{s}</text>')


def label(x, y, s, fill=DIM, anchor="start", size=11):
    return text(x, y, s.upper(), size, fill, MONO, anchor, 3)


def big(x, y, s, size, fill=BONE, anchor="start", weight="ExtraLight", track=0.0):
    """Display type as glyph outlines (falls back to <text> without the fonts)."""
    font = FONTS.get(weight)
    if font is None:
        return text(x, y, s, size, fill, SANS, anchor, track, 'font-weight="200"')
    from fontTools.pens.svgPathPen import SVGPathPen

    glyphs, cmap = font.getGlyphSet(), font.getBestCmap()
    scale = size / font["head"].unitsPerEm
    parts, pen_x = [], 0.0
    for ch in str(s):
        name = cmap.get(ord(ch), ".notdef")
        pen = SVGPathPen(glyphs)
        glyphs[name].draw(pen)
        parts.append(f'<path transform="translate({pen_x:.0f} 0)" d="{pen.getCommands()}"/>')
        pen_x += glyphs[name].width + track / scale
    pen_x -= track / scale
    shift = {"start": 0, "middle": pen_x * scale / 2, "end": pen_x * scale}[anchor]
    return f'<g fill="{fill}" transform="translate({x - shift:.1f} {y}) scale({scale:.5f} {-scale:.5f})">{"".join(parts)}</g>'


def svg(name, w, h, body, css="", title=""):
    out = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{title}">'
           f'<title>{title}</title><style>{css}@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}</style>'
           f'<rect width="{w}" height="{h}" fill="{BG}"/>{body}</svg>')
    (ART / name).write_text(out)
    print(f"{name:16} {len(out) / 1024:6.1f} KB")


def halftone(ox, oy, width, height, pitch, strips=34, fade_left=.34):
    """The ocelot of the example clip redrawn as points of light. Returns (strip groups, frame->canvas mapper)."""
    frame = Image.open(ROOT / "examples" / "ocelot" / "15.jpg").convert("L")
    fw, fh = frame.size
    cw = 700.0
    ch = cw * height / width
    left, top = 75.0, 560 - ch / 2
    cols, rows = int(width / pitch), int(height / pitch)
    crop = frame.crop((round(left), round(top), round(left + cw), round(top + ch)))
    crop = Image.fromarray(cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 5)).apply(np.asarray(crop)))
    crop = crop.filter(ImageFilter.UnsharpMask(radius=5, percent=120, threshold=2)).resize((cols, rows), Image.LANCZOS)
    lum = np.asarray(crop, dtype=float) / 255
    lum = np.clip((lum - np.percentile(lum, 20)) / (np.percentile(lum, 97.5) - np.percentile(lum, 20)), 0, 1) ** 1.35

    def canvas(px, py):
        return ox + (px - left) / cw * width, oy + (py - top) / ch * height

    gx, gy = np.meshgrid((np.arange(cols) + .5) / cols, (np.arange(rows) + .5) / rows)
    px, py = left + gx * cw, top + gy * ch
    # spotlight follows the cat's outline: body, head, legs and tail; the bright leaves in front stay dim
    cat = Image.new("L", frame.size, 0)
    ImageDraw.Draw(cat).polygon([(140, 505), (215, 498), (285, 470), (390, 447), (520, 450), (590, 462), (648, 466), (672, 540),
                                 (645, 575), (585, 560), (566, 662), (515, 668), (500, 585), (455, 590), (445, 672), (405, 668),
                                 (400, 600), (345, 590), (325, 682), (285, 682), (290, 585), (270, 535), (160, 528)], fill=255)
    cat = np.asarray(cat.filter(ImageFilter.GaussianBlur(7)), dtype=float) / 255
    spot = cat[np.clip(py.astype(int), 0, fh - 1), np.clip(px.astype(int), 0, fw - 1)]
    edge = (np.clip(gx / fade_left, 0, 1) * np.clip((1 - gx) / .10, 0, 1)
            * np.clip(gy / .16, 0, 1) * np.clip((1 - gy) / .16, 0, 1))
    v = np.clip(lum * (.36 + .64 * spot) + spot * (.10 + .22 * lum), 0, 1) * edge
    levels = 10
    q = np.minimum((v * levels).astype(int), levels - 1)
    groups = []
    for s in range(strips):
        lo, hi = s * cols // strips, (s + 1) * cols // strips
        paths = ""
        for level in range(1, levels):
            ys, xs = np.nonzero(q[:, lo:hi] == level)
            if not len(ys):
                continue
            d = "".join(f"M{ox + (x + lo + .5) * width / cols:.1f} {oy + (y + .5) * height / rows:.1f}h0" for x, y in zip(xs, ys))
            f = level / (levels - 1)
            colour = FAINT if f < .3 else DIM if f < .55 else BONE
            paths += f'<path d="{d}" stroke="{colour}" stroke-width="{pitch * (.22 + .86 * f):.2f}"/>'
        groups.append(f'<g class="s" style="animation-delay:{.15 + s * .075:.2f}s" stroke-linecap="round" fill="none">{paths}</g>')
    return "".join(groups), canvas


def brackets(x0, y0, x1, y1, n=22, colour=ACC, w=1.5):
    return (f'<path fill="none" stroke="{colour}" stroke-width="{w}" d="M{x0},{y0 + n}V{y0}H{x0 + n}M{x1 - n},{y0}H{x1}V{y0 + n}'
            f'M{x1},{y1 - n}V{y1}H{x1 - n}M{x0 + n},{y1}H{x0}V{y1 - n}"/>')


HERO_CSS = ("@keyframes on{from{opacity:0}}.s{animation:on .8s ease-out both}"
            "@keyframes lock{from{opacity:0;transform:scale(1.18)}}.lock{animation:lock .9s cubic-bezier(.2,.8,.2,1) 3.1s both}"
            "@keyframes in{from{opacity:0}}.t1{animation:in 1s .4s both}.t2{animation:in 1s 1.1s both}.t3{animation:in 1s 3.8s both}"
            "@keyframes eye{0%,100%{opacity:.9;r:9px}50%{opacity:.15;r:17px}}.eye{animation:eye 3.4s ease-in-out 3.4s infinite}"
            "@keyframes sweep{0%{transform:translateX(0);opacity:0}8%{opacity:.5}42%{opacity:.5}50%,100%{transform:translateX(760px);opacity:0}}"
            ".sweep{opacity:0;animation:sweep 9s linear 5s infinite}")


def hero():
    W, H = 1280, 600
    dots, canvas = halftone(470, 0, 800, 600, 4.4)
    (x0, y0), (x1, y1) = canvas(135, 438), canvas(686, 694)
    ex, ey = canvas(641, 523)
    body = dots
    body += (f'<g class="lock" style="transform-origin:{(x0 + x1) / 2:.0f}px {(y0 + y1) / 2:.0f}px">{brackets(round(x0), round(y0), round(x1), round(y1))}'
             f'<path d="M{x1},{y0}l-6,-44h-178" fill="none" stroke="{ACC}" stroke-width="1"/>'
             + text(x1 - 182, y0 - 53, "ocelot", 14, ACC, space=2) + text(x1 - 10, y0 - 53, ".98", 14, BONE, anchor="end") + "</g>")
    body += (f'<g class="t3"><circle class="eye" cx="{ex:.1f}" cy="{ey:.1f}" r="9" fill="{ACC}" opacity=".5"/>'
             f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="3.2" fill="#fff"/></g>')
    body += f'<rect class="sweep" x="500" y="70" width="1" height="460" fill="{ACC}"/>'
    body += (f'<g class="t1">{big(70, 292, "verifauna", 90, weight="ExtraLight", track=-1)}</g>'
             f'<g class="t2">{big(76, 352, "It knows when", 27, DIM, weight="Light")}{big(76, 390, "it does not know.", 27, ACC, weight="Light")}</g>')
    body += (label(76, 62, "camera-trap species classifier")
             + f'<path d="M76,500h250" stroke="{HAIR}"/>' + label(76, 528, "53 species", BONE)
             + label(76, 549, "cnn · lstm · fuzzy logic")
             + f'<g class="t3">{label(1210, 62, "16 frames · night infrared", DIM, "end")}</g>')
    svg("hero.svg", W, H, body, HERO_CSS, "Verifauna. A camera-trap species classifier that knows when it does not know.")


def social():
    """1280x640 card for the repository's social preview (rendered to PNG separately)."""
    W, H = 1280, 640
    dots, canvas = halftone(470, 0, 800, 640, 4.6)
    (x0, y0), (x1, y1) = canvas(135, 438), canvas(686, 694)
    ex, ey = canvas(641, 523)
    body = (dots + brackets(round(x0), round(y0), round(x1), round(y1), w=2) + f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="4" fill="#fff"/>'
            + big(80, 320, "verifauna", 96, weight="ExtraLight", track=-1)
            + big(86, 392, "It knows when", 32, DIM, weight="Light") + big(86, 436, "it does not know.", 32, ACC, weight="Light")
            + label(86, 560, "camera-trap species classifier", BONE, size=14))
    svg("social.svg", W, H, body, "", "Verifauna")


def pipeline():
    W, H = 1200, 400
    y = 226
    css = ("@keyframes run{0%{transform:translateX(0);opacity:0}4%{opacity:1}92%{opacity:1}100%{transform:translateX(840px);opacity:0}}"
           ".run{animation:run 5s linear infinite}"
           "@keyframes ping{0%,16%,100%{r:6px;stroke-width:1.2}7%{r:13px;stroke-width:2.4}}.ping{animation:ping 5s infinite}")
    body = label(70, 52, "from a night clip to an honest answer")
    body += f'<path d="M70,{y}H910" stroke="{FAINT}"/>'
    steps = [("sample", "up to 16 frames", "spread evenly"), ("detect", "MegaDetector v5a", "box and zoom"),
             ("see", "ConvNeXt-Base", "2048 numbers a frame"), ("remember", "LSTM, 256 units", "frames in order"),
             ("doubt", "Mamdani fuzzy", "10 rules")]
    for k, (verb, a, b) in enumerate(steps):
        x = 70 + k * 210
        anchor = "start" if k == 0 else "end" if k == 4 else "middle"
        body += (f'<circle class="ping" style="animation-delay:{k * 1.16:.2f}s" cx="{x}" cy="{y}" r="6" fill="{BG}" stroke="{ACC}" stroke-width="1.2"/>'
                 + big(x, y - 34, verb, 31, BONE, anchor) + text(x, y + 40, a, 13, BONE, SANS, anchor) + text(x, y + 61, b, 11.5, DIM, MONO, anchor))
    body += (f'<g class="run"><path d="M30,{y}H70" stroke="url(#tail)" stroke-width="2"/><circle cx="70" cy="{y}" r="3.5" fill="#fff"/></g>'
             f'<defs><linearGradient id="tail" gradientUnits="userSpaceOnUse" x1="30" x2="70" y1="0" y2="0">'
             f'<stop stop-color="{ACC}" stop-opacity="0"/><stop offset="1" stop-color="{ACC}"/></linearGradient></defs>')
    body += (f'<path d="M280,{y - 76}C300,{y - 150} 880,{y - 150} 908,{y - 76}" fill="none" stroke="{DIM}" stroke-dasharray="2 5"/>'
             + text(594, y - 142, "detector confidence for animal, person, vehicle", 11, DIM, MONO, "middle"))
    for k, (answer, colour) in enumerate([("known species", ACC), ("not sure", BONE), ("no animal", DIM), ("person", DIM), ("vehicle", DIM)]):
        ay = y - 84 + k * 42
        body += (f'<path d="M920,{y}C960,{y} 950,{ay} 990,{ay}" fill="none" stroke="{ACC if k == 0 else FAINT}"/>'
                 f'<circle cx="996" cy="{ay}" r="2.5" fill="{colour}"/>' + label(1012, ay + 4, answer, colour, size=12))
    body += (f'<path d="M70,338H1130" stroke="{HAIR}"/>'
             + text(70, 368, "pretrained, used as is: MegaDetector", 11.5)
             + text(1130, 368, "trained here: last ConvNeXt stage and head, whole LSTM", 11.5, anchor="end"))
    svg("pipeline.svg", W, H, body, css, "Pipeline: sample, detect, see, remember, doubt, then one of five answers")


def fuzzy():
    W, H = 1200, 560
    css = "@keyframes rise{from{opacity:0;transform:translateY(10px)}}.r{animation:rise 1s ease-out both}"
    body = label(70, 52, "the doubt layer on two real test clips")
    ox, oy, pw, ph = 70, 150, 330, 130
    body += text(70, 104, "Each input is read as low, medium and high at once.", 13, DIM, SANS)
    for term, colour, dash in [("low", DIM, "2 4"), ("medium", BONE, ""), ("high", ACC, "")]:
        pts = " ".join(f"{ox + x * pw:.1f},{oy + ph - v * ph:.1f}" for x, v in zip(FZ.X, FZ.IN[term]))
        body += f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="1.4" stroke-dasharray="{dash}"/>'
    for x, term, colour in [(.1, "low", DIM), (.5, "medium", BONE), (.9, "high", ACC)]:
        body += label(ox + x * pw, oy - 12, term, colour, "middle", 10)
    body += f'<path d="M{ox},{oy + ph}H{ox + pw}" stroke="{FAINT}"/>'
    for v in (0, .5, 1):
        body += text(ox + v * pw, oy + ph + 20, v, 10, DIM, MONO, "middle")
    rules = [("IF confidence is high AND margin is high", BONE), ("THEN support for “known” is high", ACC),
             ("IF confidence is low", BONE), ("THEN support for “known” is low", ACC)]
    for k, (line, colour) in enumerate(rules):
        body += text(70, 358 + k * 24 + (18 if k > 1 else 0), line, 12.5, colour)
    body += (text(70, 504, "strength: min · combine: max", 11) + text(70, 524, "defuzzify: centroid · below 50: not sure", 11))

    clips = [("Ocelot, 16 frames", {"animal": .975, "conf": .983, "margin": .981, "agree": .875}, ACC),
             ("Plains zebra at night, 1 frame", {"animal": .920, "conf": .291, "margin": .005, "agree": 1.0}, BONE)]
    names = {"animal": "animal box", "conf": "confidence", "margin": "margin", "agree": "agreement"}
    for k, (title, x, colour) in enumerate(clips):
        top = 100 + k * 224
        body += f'<path d="M470,{top - 18}H1130" stroke="{HAIR}"/>' + text(470, top + 16, title, 17, BONE, SANS)
        for j, key in enumerate(names):
            y = top + 56 + j * 34
            body += (text(470, y + 4, names[key], 11) + f'<path d="M570,{y}h110" stroke="{FAINT}"/>'
                     f'<path d="M570,{y}h{110 * x[key]:.1f}" stroke="{colour}" stroke-width="1.5"/>'
                     f'<circle cx="{570 + 110 * x[key]:.1f}" cy="{y}" r="3.5" fill="{colour}"/>'
                     + text(724, y + 4, f"{x[key]:.2f}", 11, BONE, MONO, "end"))
        support, _ = FZ.support("known", x)
        agg = np.zeros_like(FZ.Y)
        for conds, out, _ in FZ.RULES["known"]:
            w = min(float(np.interp(x[n], FZ.X, FZ.IN[t])) for n, t in conds)
            agg = np.fmax(agg, np.fmin(w, FZ.OUTSET[out]))
        gx, gy, gw, gh = 760, top + 52, 200, 100
        pts = " ".join(f"{gx + v / 100 * gw:.1f},{gy + gh - a * gh:.1f}" for v, a in zip(FZ.Y, agg))
        cx = gx + support / 100 * gw
        body += (f'<polygon points="{gx},{gy + gh} {pts} {gx + gw},{gy + gh}" fill="{colour}" opacity=".13"/>'
                 f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="1.3"/><path d="M{gx},{gy + gh}H{gx + gw}" stroke="{FAINT}"/>'
                 f'<path d="M{gx + gw / 2},{gy - 10}V{gy + gh}" stroke="{RED}" stroke-dasharray="2 4" opacity=".8"/>'
                 f'<path d="M{cx:.1f},{gy - 10}V{gy + gh + 6}" stroke="{colour}" stroke-width="1.6"/>'
                 + text(gx + gw / 2, gy + gh + 24, "50", 10, RED, MONO, "middle"))
        verdict = "known" if FZ.decide(x)["verdict"] == "known" else "not sure"
        body += (f'<g class="r" style="animation-delay:{.3 + k * .5}s">{big(1130, top + 112, f"{support:.0f}", 92, colour, "end")}'
                 f'{label(1128, top + 148, verdict, colour, "end", 12)}</g>')
    svg("fuzzy.svg", W, H, body, css, "Two worked examples of the Mamdani fuzzy decision layer")


def clips():
    """Every test clip as one dot."""
    W, H = 1200, 600
    rows = list(csv.DictReader(open(OUT / "test_predictions.csv")))
    groups = Counter()
    for r in rows:
        groups[("said" if r["verdict"] == "known" else "held", r["true"] == r["predicted"])] += 1
    good, bad, held_ok, held_bad = (groups[k] for k in [("said", True), ("said", False), ("held", True), ("held", False)])
    order = ["good"] * good + ["bad"] * bad + ["held_bad"] * held_bad + ["held_ok"] * held_ok
    cols = 37
    gap = 1060 / (cols - 1)
    css = "@keyframes pop{from{opacity:0}}.c{animation:pop .5s ease-out both}"
    body = label(70, 52, f"every one of the {len(rows)} test clips, one dot each")
    n_rows = math.ceil(len(order) / cols)
    per_col = {}
    for i, kind in enumerate(order):
        col, row = i // n_rows, i % n_rows
        x, y = 70 + col * gap, 232 + row * 21.5
        mark = {"good": f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{ACC}"/>',
                "bad": f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{RED}"/>',
                "held_bad": f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.2" fill="none" stroke="{RED}" stroke-width="1.5"/>',
                "held_ok": f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.2" fill="none" stroke="{DIM}" stroke-width="1.3"/>'}[kind]
        per_col.setdefault(col, []).append(mark)
    body += "".join(f'<g class="c" style="animation-delay:{c * .045:.2f}s">{"".join(m)}</g>' for c, m in per_col.items())
    said = good + bad
    stats = [(70, f"{(good + held_ok) / len(rows):.1%}", "right if forced to answer", BONE),
             (450, f"{good / said:.1%}", "right when it says known", ACC),
             (830, f"{held_bad} of {bad + held_bad}", "wrong guesses held back", BONE)]
    for x, value, caption, colour in stats:
        body += big(x, 156, value, 68, colour) + label(x + 3, 186, caption, DIM)
    legend = [(f'<circle r="6" fill="{ACC}"/>', f"named, right · {good}"), (f'<circle r="6" fill="{RED}"/>', f"named, wrong · {bad}"),
              (f'<circle r="5.2" fill="none" stroke="{RED}" stroke-width="1.5"/>', f"held back, guess was wrong · {held_bad}"),
              (f'<circle r="5.2" fill="none" stroke="{DIM}" stroke-width="1.3"/>', f"held back, guess was right · {held_ok}")]
    for x, (mark, caption) in zip([76, 300, 530, 860], legend):
        body += f'<g transform="translate({x} 546)">{mark}</g>' + text(x + 16, 550, caption, 11.5, BONE)
    svg("clips.svg", W, H, body, css, f"{good} clips named correctly, {bad} named wrongly, {held_ok + held_bad} held back")
    return {"good": good, "bad": bad, "held_ok": held_ok, "held_bad": held_bad}


def species():
    """53 species as one ring: ray length is the number of sequences."""
    W, H = 1200, 860
    rows = read_csv(SPLITS_V4)
    areas = [("Missouri", "Panama · Netherlands", ACC), ("ENA24", "Eastern North America", BONE),
             ("Snapshot Kruger", "South Africa", DIM)]
    counts, home = Counter(r["label"] for r in rows), {}
    per_area = Counter((r["label"], r["dataset"]) for r in rows)
    for sp in counts:
        home[sp] = max(range(3), key=lambda k: per_area[(sp, areas[k][0])])
    order = sorted(counts, key=lambda s: (home[s], -counts[s], s))
    cx, cy, inner, longest = 600, 430, 132, 172
    css = "@keyframes ray{from{opacity:0}}.y{animation:ray .7s ease-out both}"
    body = label(70, 52, "what it can name")
    top = max(counts.values())
    for i, sp in enumerate(order):
        a = -90 + (i + .5) * 360 / len(order)
        length = 14 + (longest - 14) * math.sqrt(counts[sp] / top)
        colour = areas[home[sp]][2]
        flip = 90 < a % 360 < 270
        end = inner + length
        ray = (f'<path d="M{inner},0H{end:.1f}" stroke="{colour}" stroke-width="1.6"/><circle cx="{end:.1f}" r="3.2" fill="{colour}"/>')
        name = (f'<text x="{-(end + 12) if flip else end + 12:.1f}" y="3.8" font-family="{SANS}" font-size="11.5" fill="{BONE}" '
                f'text-anchor="{"end" if flip else "start"}" {"transform=\"rotate(180)\"" if flip else ""}>{nice(sp)}</text>')
        body += f'<g transform="translate({cx} {cy}) rotate({a:.2f})"><g class="y" style="animation-delay:{i * .03:.2f}s">{ray}{name}</g></g>'
    body += (big(cx, cy + 14, str(len(order)), 78, BONE, "middle") + label(cx + 2, cy + 46, "species", DIM, "middle")
             + f'<circle cx="{cx}" cy="{cy}" r="{inner - 14}" fill="none" stroke="{HAIR}"/>')
    n = Counter(r["dataset"] for r in rows)
    for k, (name, place, colour) in enumerate(areas):
        y = 716 + k * 46
        listed = len({r["label"] for r in rows if r["dataset"] == name})
        body += (f'<path d="M70,{y - 4}h28" stroke="{colour}" stroke-width="2"/>' + text(112, y, name, 13.5, BONE, SANS)
                 + text(112, y + 18, f"{place} · {listed} species · {n[name]:,} sequences", 10.5))
    s = Counter(r["split"] for r in rows)
    body += (big(1130, 780, f"{len(rows):,}", 46, BONE, "end") + label(1128, 806, "sequences", DIM, "end")
             + text(1130, 828, f'{s["train"]:,} train · {s["val"]} validation · {s["test"]} test', 11, DIM, MONO, "end"))
    svg("species.svg", W, H, body, css, "Radial chart of sequences for each of the 53 species")


def training():
    W, H = 1200, 340
    hist = json.loads((OUT / "history_lstm_v4.json").read_text())
    css = "@keyframes draw{from{stroke-dashoffset:1}}.d{stroke-dasharray:1;animation:draw 2.6s ease-out both}"
    body = label(70, 52, f"the lstm learning · {len(hist)} epochs")
    x0, y0, pw, ph = 70, 90, 800, 200

    def at(i, v):
        return x0 + i / (len(hist) - 1) * pw, y0 + ph - (max(v, .3) - .3) / .7 * ph

    for v in (.5, .75, 1.0):
        y = at(0, v)[1]
        body += f'<path d="M{x0},{y:.1f}H{x0 + pw}" stroke="{HAIR}"/>' + text(x0 + pw + 10, y + 4, f"{v:.0%}", 10)
    for key, colour, w in [("train_acc", FAINT, 1.4), ("val_acc", ACC, 2)]:
        pts = " ".join("{:.1f},{:.1f}".format(*at(i, r[key])) for i, r in enumerate(hist))
        body += f'<polyline class="d" pathLength="1" points="{pts}" fill="none" stroke="{colour}" stroke-width="{w}" stroke-linejoin="round"/>'
    best = max(range(len(hist)), key=lambda i: hist[i]["val_acc"])
    bx, by = at(best, hist[best]["val_acc"])
    body += (f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="4" fill="#fff"/>'
             + big(1130, 190, f'{hist[best]["val_acc"]:.1%}', 54, ACC, "end")
             + label(1128, 220, f'best validation · epoch {hist[best]["epoch"]}', DIM, "end", 10)
             + f'<path d="M950,262h24" stroke="{ACC}" stroke-width="2"/>' + text(984, 266, "validation", 11, BONE)
             + f'<path d="M950,286h24" stroke="{FAINT}" stroke-width="2"/>' + text(984, 290, "train", 11, BONE)
             + text(x0, y0 + ph + 26, "epoch 1", 10) + text(x0 + pw, y0 + ph + 26, f"epoch {len(hist)}", 10, anchor="end"))
    svg("training.svg", W, H, body, css, "LSTM training and validation accuracy by epoch")


def confusion():
    W, H = 1200, 700
    rows = list(csv.DictReader(open(OUT / "test_predictions.csv")))
    labels = sorted({r["label"] for r in read_csv(SPLITS_V4)})
    idx = {c: i for i, c in enumerate(labels)}
    M = np.zeros((len(labels), len(labels)))
    for r in rows:
        M[idx[r["true"]], idx[r["predicted"]]] += 1
    N = M / np.maximum(M.sum(1, keepdims=True), 1)
    x0, y0, c = 74, 96, 10.4
    side = c * len(labels)
    body = label(70, 52, "where it gets confused")
    for k in range(0, len(labels) + 1, 4):
        body += (f'<path d="M{x0 + k * c:.1f},{y0}v{side:.1f}M{x0},{y0 + k * c:.1f}h{side:.1f}" stroke="{HAIR}" stroke-width=".6"/>')
    for i, j in zip(*np.nonzero(N)):
        body += (f'<circle cx="{x0 + (j + .5) * c:.1f}" cy="{y0 + (i + .5) * c:.1f}" r="{1.4 + 3.8 * math.sqrt(N[i, j]):.2f}" '
                 f'fill="{ACC if i == j else RED}"><title>{nice(labels[i])} → {nice(labels[j])}: {int(M[i, j])}</title></circle>')
    body += label(x0 + side / 2, y0 + side + 30, "predicted →", DIM, "middle", 10)
    body += text(50, y0 + side / 2, "TRUE →", 10, DIM, MONO, "middle", 3, f'transform="rotate(-90 50 {y0 + side / 2})"')
    off = sorted(((int(M[i, j]), labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels))
                  if i != j and M[i, j]), key=lambda t: (-t[0], t[1]))
    wrong = len(rows) - int(np.trace(M))
    body += (big(700, 176, str(wrong), 68, BONE) + label(703, 208, f"mistakes in {len(rows)} clips", DIM)
             + label(700, 266, "most frequent mix-ups", ACC, size=10))
    for k, (count, a, b) in enumerate(off[:8]):
        y = 306 + k * 42
        body += (f'<path d="M700,{y + 15}H1130" stroke="{HAIR}"/>' + text(700, y, nice(a), 13.5, BONE, SANS)
                 + text(890, y, "→", 13, RED, SANS, "middle") + text(916, y, nice(b), 13.5, DIM, SANS)
                 + text(1130, y, f"×{count}", 12, BONE, MONO, "end"))
    svg("confusion.svg", W, H, body, "", "Confusion matrix over 53 species and the most frequent mix-ups")


if __name__ == "__main__":
    ART.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        from fontTools.ttLib import TTFont

        FONTS = {w: TTFont(Path(sys.argv[1]) / f"Poppins-{w}.ttf") for w in ("Light", "ExtraLight")}
    for build in (hero, pipeline, fuzzy, clips, species, training, confusion, social):
        result = build()
        if result:
            print(result)
