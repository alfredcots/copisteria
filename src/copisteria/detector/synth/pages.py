"""Training pages for the detector fine-tune: PDMX scores rendered by Verovio, with tremolo abbreviations written into
most of them (bTrem 1-3 strokes across a stem, fTrem 1-3 floating beams between two notes), a random engraving
style, scan-like degradations, and labels in copisteria.detector.small.export's format.

    python -m copisteria.detector.synth.pages OUT_DIR POOL.txt N [--seed S] [--plain 0.3]

Needs verovio and cairosvg (pip install .[synth]). POOL.txt: e.g. the PDMX scores (zenodo.org/records/15571083)
of its no_license_conflict and deduplicated subsets.

POOL.txt lists .mxl files (one path per line). Each page writes OUT_DIR/pages/<id>.png (degraded), <id>.clean.png,
<id>.mei, <id>.svg and OUT_DIR/labels/<id>.json, and appends its row to OUT_DIR/index.jsonl. Labels: from the SVG for
the classes whose boxes the released detector's labels share (svglabels.SVG_FAMS), from copista-28m's detections
(confidence >= 0.5) on the clean page for the rest, none for the classes the detector does not read (artic). A pseudo
label inside a tremolo's box is dropped (the released detector reads strokes as beams / flags there).
"""
from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import random
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cairosvg
import numpy as np
import verovio
from PIL import Image, ImageFilter

from ...paths import DETECTORS, MODELS
from .labels import elements, tremolo_strokes

MEI_NS = "http://www.music-encoding.org/ns/mei"
M = "{%s}" % MEI_NS
XMLID = "{http://www.w3.org/XML/1998/namespace}id"
ET.register_namespace("", MEI_NS)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
TAX = json.loads((MODELS / "yolo_v7_taxonomy.json").read_text())["classes"]
PNG_W = 2480
STEPS = "cdefgab"
FONTS = ["Leipzig", "Leipzig", "Bravura", "Bravura", "Leland", "Gootville"]
# label sources (class family -> where its boxes come from)
SVG_FAMS = {"note", "rest", "mRest", "beam", "flag", "accid", "dots", "clef", "keySig", "meterSig", "curve", "fermata",
            "trill", "dynam", "bTrem", "fTrem"}
SKIP_FAMS = {"artic"}
CURVE_PAD = (-0.10, -0.03, 0.19, 0.08)        # the released labels' curve box against Verovio's, staff spaces
ATTR_KEYS = {"staff_position", "stem_dir", "dots", "grace", "voice_slot"}


# ---------------------------------------------------------------------------------------------------------------
# tremolos into the MEI

def _parents(root):
    return {c: p for p in root.iter() for c in p}


def _new_id(rng):
    return "t" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(10))


def _shift(note, rng):
    """The same note moved a third to an octave (the other note of an fTrem), without accidentals or ties."""
    p, o = note.get("pname"), note.get("oct")
    if not p or not o or not o.lstrip("-").isdigit():
        return None
    k = STEPS.index(p) + int(o) * 7 + rng.choice([-7, -5, -4, -3, -2, 2, 3, 4, 5, 7])
    n = ET.Element(M + "note", {"pname": STEPS[k % 7], "oct": str(k // 7), "dur": note.get("dur"), XMLID: _new_id(rng)})
    for a in ("stem.dir", "staff", "dots"):
        if note.get(a):
            n.set(a, note.get(a))
    return n


def add_tremolos(root, rng, density):
    """Turn runs of notes into tremolos, staff by staff and bar by bar (real tremolos come in passages): in a chosen
    staff-bar, notes and chords outside beams become bTrem (quarter, half, whole: 1-3 strokes; eighth: 1-2; 16th: 1)
    or, a half / whole / quarter now and then, an fTrem with a second note. Returns (bTrem, fTrem) counts."""
    par = _parents(root)
    nb = nf = 0
    for staff in root.iter(M + "staff"):
        if rng.random() > density:
            continue
        f_rate = rng.choice([0.0, 0.2, 0.5])
        for layer in staff.iter(M + "layer"):
            for el in list(layer.iter()):
                if el.tag not in (M + "note", M + "chord"):
                    continue
                pa = par.get(el)
                if pa is None or pa.tag in (M + "chord", M + "bTrem", M + "fTrem", M + "tuplet", M + "beam"):
                    continue
                if el.get("grace") or el.get("cue") or (el.tag == M + "note" and par.get(el).tag == M + "chord"):
                    continue
                dur = el.get("dur")
                if dur not in ("1", "2", "4", "8", "16") or rng.random() < 0.15:
                    continue
                idx = list(pa).index(el)
                if el.tag == M + "note" and dur in ("1", "2", "4") and rng.random() < f_rate:
                    other = _shift(el, rng)
                    if other is None:
                        continue
                    beams = rng.choice([1, 2, 3] if dur != "4" else [1, 2])
                    own = 0 if dur in ("1", "2", "4") else 1
                    ft = ET.Element(M + "fTrem", {XMLID: _new_id(rng), "unitdur": str(2 ** (2 + own + beams))})
                    pa.remove(el); ft.append(el); ft.append(other); pa.insert(idx, ft)
                    for a in ("tie", "dots"):
                        el.attrib.pop(a, None)
                    nf += 1
                else:
                    n = {"1": [1, 2, 3], "2": [1, 2, 3], "4": [1, 2, 3, 3], "8": [1, 2, 2], "16": [1]}[dur]
                    n = rng.choice(n)
                    bt = ET.Element(M + "bTrem", {XMLID: _new_id(rng)})
                    el.set("stem.mod", f"{n}slash")
                    pa.remove(el); bt.append(el); pa.insert(idx, bt)
                    nb += 1
                par[el] = pa                                   # stale, but only read for the checks above
    return nb, nf


# ---------------------------------------------------------------------------------------------------------------
# scan-like degradations (boxes unchanged: no geometry)

def degrade(im: Image.Image, rng) -> Image.Image:
    a = np.asarray(im.convert("L"), np.float32)
    if rng.random() < 0.3:                                         # ink weight: a little thinner or bolder (half
        k = rng.choice([ImageFilter.MinFilter(3), ImageFilter.MaxFilter(3)])    # a 3x3 filter: thin lines survive)
        f = np.asarray(Image.fromarray(a.astype(np.uint8)).filter(k), np.float32)
        a = 0.5 * (a + f)
    if rng.random() < 0.6:                                         # resolution loss
        f = rng.uniform(0.45, 0.85)
        h, w = a.shape
        small = Image.fromarray(a.astype(np.uint8)).resize((int(w * f), int(h * f)), Image.BILINEAR)
        a = np.asarray(small.resize((w, h), Image.BILINEAR), np.float32)
    if rng.random() < 0.5:
        a = np.asarray(Image.fromarray(a.astype(np.uint8)).filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2))), np.float32)
    paper, ink = rng.uniform(215, 255), rng.uniform(0, 60)          # contrast: grey paper, grey ink
    a = ink + (paper - ink) * (a / 255.0)
    if rng.random() < 0.5:                                         # uneven paper
        h, w = a.shape
        g = np.asarray(Image.fromarray((np.random.default_rng(rng.randrange(1 << 30)).random((8, 6)) * 255).astype(np.uint8))
                       .resize((w, h), Image.BICUBIC), np.float32) / 255.0
        a = a - g * rng.uniform(0, 30)
    a = a + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(0, 12), a.shape)
    a = np.clip(a, 0, 255).astype(np.uint8)
    out = Image.fromarray(a)
    if rng.random() < 0.15:                                        # a binarised scan
        t = rng.uniform(110, 170)
        out = out.point(lambda v: 255 if v > t else 0)
    if rng.random() < 0.6:                                         # JPEG
        buf = io.BytesIO(); out.save(buf, "JPEG", quality=rng.randint(35, 90)); out = Image.open(buf).convert("L")
    return out


# ---------------------------------------------------------------------------------------------------------------

def _box(e):
    x, y, w, h = e["bbox"]
    return [x, y, x + w, y + h]


def page_labels(svg, mei, dets, rng_unused=None):
    els, staves, sp = elements(svg, mei, PNG_W, TAX)
    out = []
    trem = [_box(e) for e in els if e["type"] in ("bTrem", "fTrem")]
    for e in els:
        if e["type"] not in SVG_FAMS:
            continue
        if e["type"] == "curve":
            b = _box(e)
            b = [b[0] + CURVE_PAD[0] * sp, b[1] + CURVE_PAD[1] * sp, b[2] + CURVE_PAD[2] * sp, b[3] + CURVE_PAD[3] * sp]
            e["bbox"] = [round(b[0], 1), round(b[1], 1), round(b[2] - b[0], 1), round(b[3] - b[1], 1)]
        out.append(e)
    for d in dets:
        fam = d["cls"].split("_")[0]
        if d["conf"] < 0.5 or fam in SVG_FAMS or fam in SKIP_FAMS:
            continue
        x0, y0, x1, y1 = d["xyxy"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if any(t[0] <= cx <= t[2] and t[1] <= cy <= t[3] for t in trem):
            continue
        typ, _, sub = d["cls"].partition("_")
        out.append({"id": None, "type": typ, "subtype": sub or None, "bbox": [x0, y0, x1 - x0, y1 - y0], "attrs": {},
                    "pseudo": round(d["conf"], 3)})
    return out, staves, sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("pool"); ap.add_argument("n", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plain", type=float, default=0.3, help="share of pages left without tremolos")
    a = ap.parse_args()
    out = Path(a.out)
    for d in ("pages", "labels"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    pool = [l.strip() for l in Path(a.pool).read_text().splitlines() if l.strip()]
    rng.shuffle(pool)
    from ...detect import Detector
    det = Detector(DETECTORS["28m"][0])
    index = (out / "index.jsonl").open("a")
    # every score is noted before Verovio sees it, so a run started again (Verovio can crash the process on a
    # score) goes on past the scores already tried, the one that crashed it among them
    seen = out / "tried.txt"
    done = set(seen.read_text().split()) if seen.exists() else set()
    seen = seen.open("a")
    made = sum(1 for _ in (out / "labels").glob(f"s{a.seed}_*.json"))
    tried = 0
    t0 = time.time()
    for path in pool:
        if made >= a.n:
            break
        if path in done:
            continue
        seen.write(path + "\n"); seen.flush()
        tried += 1
        pid = f"s{a.seed}_{made:05d}"
        try:
            tk = verovio.toolkit()
            pw = rng.choice([1700, 1900, 2100, 2100, 2300, 2500])
            opts = {"pageWidth": pw, "pageHeight": int(pw * 1.4143), "adjustPageHeight": False, "breaks": "auto",
                    "footer": "none", "header": rng.choice(["none", "auto"]), "svgBoundingBoxes": True,
                    "font": rng.choice(FONTS), "spacingStaff": rng.randint(6, 14), "spacingSystem": rng.randint(6, 16),
                    "spacingLinear": rng.uniform(0.2, 0.3), "spacingNonLinear": rng.uniform(0.5, 0.7)}
            tk.setOptions(opts)
            if not tk.loadZipDataBase64(base64.b64encode(Path(path).read_bytes()).decode()):
                continue
            root = ET.fromstring(tk.getMEI())
            plain = rng.random() < a.plain
            nb = nf = 0
            if not plain:
                nb, nf = add_tremolos(root, rng, density=rng.uniform(0.2, 0.6))
                if nb + nf == 0:
                    continue
            mei = ET.tostring(root, encoding="unicode")
            if not tk.loadData(mei):
                continue
            pages = tk.getPageCount()
            if pages == 0:
                continue
            pg = rng.randint(1, min(pages, 3))
            svg = tk.renderToSVG(pg)
            strokes = tremolo_strokes(svg, PNG_W)
            if not plain and not strokes:
                continue
            clean = out / "pages" / f"{pid}.clean.png"
            cairosvg.svg2png(bytestring=svg.encode(), write_to=str(clean), output_width=PNG_W, background_color="white")
            im = Image.open(clean).convert("L")
            els0, staves, sp = elements(svg, mei, PNG_W, TAX)
            if sum(1 for e in els0 if e["type"] == "note") < 20:
                continue
            dets = det.run(clean, sp, conf=0.3)
            els, staves, sp = page_labels(svg, mei, dets)
            png = out / "pages" / f"{pid}.png"
            degrade(im, rng).save(png)
            (out / "pages" / f"{pid}.mei").write_text(mei)
            (out / "pages" / f"{pid}.svg").write_text(svg)
            src = Path(path).stem
            lab = {"image": {"width": im.width, "height": im.height}, "staff_space": sp, "elements": els, "staves": staves,
                   "meta": {"mxl": src, "page": pg, "opts": opts, "plain": plain, "bTrem": nb, "fTrem": nf,
                            "strokes": strokes}}
            (out / "labels" / f"{pid}.json").write_text(json.dumps(lab))
            index.write(json.dumps({"labels": f"labels/{pid}.json", "image": f"pages/{pid}.png", "source": src}) + "\n")
            index.flush()
            made += 1
            if made % 10 == 0:
                print(f"{made} pages ({tried} tried in this run) {(time.time() - t0) / max(1, tried):.1f} s/score", flush=True)
        except Exception as ex:                       # a score Verovio cannot lay out: the next one
            print("skip", Path(path).name, type(ex).__name__, str(ex)[:120], flush=True)
    print(f"done: {made} pages from {tried} scores")


if __name__ == "__main__":
    main()
