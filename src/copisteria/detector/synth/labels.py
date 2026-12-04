"""Detector labels from a Verovio render (svgBoundingBoxes): every SVG group that maps to a class of the v7 taxonomy,
with its own box in PNG pixels and, for notes and rests, the attributes the detector predicts (staff_position,
stem.dir, dots, grace, voice_slot), read from the MEI the page was rendered from.

    elements(svg, mei, png_width, classes) -> (elements in export.py's label format, staves, staff space px)
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from .svg import SVG, Page

MEI = "{http://www.music-encoding.org/ns/mei}"
XMLID = "{http://www.w3.org/XML/1998/namespace}id"
HREF = "{http://www.w3.org/1999/xlink}href"
DUR = {"1": "whole", "2": "half", "4": "quarter", "8": "eighth", "16": "16th", "32": "32nd", "64": "64th",
       "128": "128th", "256": "256", "512": "512", "breve": "breve", "long": "long"}
ACCID = {"s": "sharp", "f": "flat", "n": "natural", "x": "dsharp", "ss": "dsharp", "ff": "dflat", "ns": "natsharp",
         "nf": "natflat", "su": "su", "sd": "sd", "fu": "fu", "fd": "fd", "nu": "nu", "nd": "nd", "1qf": "1qf",
         "3qf": "3qf", "1qs": "1qs", "3qs": "3qs", "bf": "bf", "ks": "ks"}
GLYPH_STROKES = {"E220": 1, "E221": 2, "E222": 3, "E223": 4, "E224": 5}
# SMuFL clef glyph -> (shape, octave suffix); the line comes from where its origin sits on the staff
CLEF_GLYPH = {"E050": ("G", ""), "E051": ("G", "_15b"), "E052": ("G", "_8b"), "E053": ("G", "_8a"), "E054": ("G", "_15a"),
              "E05C": ("C", ""), "E062": ("F", ""), "E063": ("F", "_15b"), "E064": ("F", "_8b"), "E065": ("F", "_8a"),
              "E066": ("F", "_15a"), "E069": ("perc", ""), "E06A": ("perc", ""), "E06D": ("TAB5", "")}
PLAIN = {"beam", "flag", "arpeg", "breath", "caesura", "fermata", "trill", "mordent", "pedal", "gliss", "bTrem",
         "fTrem", "mRpt", "multiRpt", "multiRest", "tupletBracket", "tupletNum"}


def _mei_index(mei: str):
    root = ET.fromstring(mei)
    by_id, parent = {}, {}
    for p in root.iter():
        for c in p:
            parent[c] = p
        i = p.get(XMLID)
        if i:
            by_id[i] = p
    return by_id, parent


def _up(el, parent, tag):
    p = parent.get(el)
    while p is not None and p.tag != MEI + tag:
        p = parent.get(p)
    return p


def _name(cls: str, classes: set[str]) -> str | None:
    if cls in classes:
        return cls
    fam = cls.split("_")[0]
    return f"{fam}_x" if f"{fam}_x" in classes else (fam if fam in classes else None)


def elements(svg: str, mei: str, png_width: int, classes):
    classes = set(classes)
    P = Page(svg, png_width)
    by_id, parent = _mei_index(mei)
    sp = P.sp
    staves, staff_geo, x_span, bottom = [], {}, {}, {}
    merged = {}                                   # Verovio draws a staff per measure: one per system and staff
    for g in P.groups("staff"):
        ys, x0, x1 = P.staff_lines(g)
        if len(ys) != 5:
            continue
        lines = [P.px([x0, y, x1, y])[1] for y in ys]
        X0, X1 = P.px([x0, 0, x1, 0])[0], P.px([x0, 0, x1, 0])[2]
        mid, half = lines[2], (lines[4] - lines[0]) / 8
        staff_geo[g] = (mid, half)
        x_span[g] = (X0, X1)
        bottom[g] = ys[4]
        meas, sysg = P.ancestor(g, "measure"), P.ancestor(g, "system")
        k = [c for c in meas if c.tag == SVG + "g" and (c.get("class") or "").split()[:1] == ["staff"]].index(g) \
            if meas is not None else 0
        key = (id(sysg), k)
        if key in merged:
            merged[key]["x0"] = min(merged[key]["x0"], round(X0, 1)); merged[key]["x1"] = max(merged[key]["x1"], round(X1, 1))
        else:
            merged[key] = {"staff": k + 1, "x0": round(X0, 1), "x1": round(X1, 1), "lines": [round(v, 1) for v in lines]}
    staves = list(merged.values())

    def geo(g):
        st = P.ancestor(g, "staff")
        return staff_geo.get(st) if st is not None else None

    out = []

    def add(g, cls, box=None, **extra):
        name = _name(cls, classes)
        box = box or P.box(g)
        if name is None or box is None:
            return
        typ, _, sub = name.partition("_")
        e = {"id": g.get("id"), "type": typ, "subtype": sub or None,
             "bbox": [round(box[0], 1), round(box[1], 1), round(box[2] - box[0], 1), round(box[3] - box[1], 1)],
             "attrs": {}}
        e.update(extra)
        out.append(e)
        return e

    def pos_of(g, box):
        G = geo(g)
        if G is None:
            return None
        mid, half = G
        return int(round((mid - (box[1] + box[3]) / 2) / half))

    def voice_of(g):
        """Which voice on this staff: the rank of the note's layer among the staff's layers in the measure."""
        lay = P.ancestor(g, "layer")
        m = by_id.get(lay.get("id")) if lay is not None else None
        if m is None:
            return None
        sib = [c for c in parent[m] if c.tag == MEI + "layer"]
        try:
            ns = sorted(int(c.get("n") or 0) for c in sib)
            return str(min(8, ns.index(int(m.get("n") or 0)) + 1))
        except ValueError:
            return None

    def origin_y(g):
        """y (px) of the group's first glyph's origin (its <use> translate), or None."""
        u = next(iter(g.iter(SVG + "use")), None)
        t = re.findall(r"[-\d.]+", u.get("transform", "")) if u is not None else []
        return P.px([0, float(t[1]), 0, float(t[1])])[1] if len(t) >= 2 else None

    def rest_pos(g, box):
        """A rest's position as the released labels have it: its glyph's origin (a whole rest hangs from line 4,
        position 2; a half rest sits on line 3, position 0), on the nearest staff."""
        y = origin_y(g)
        y = (box[1] + box[3]) / 2 if y is None else y
        cx = (box[0] + box[2]) / 2
        near = [(abs(y - mid), mid, half) for st, (mid, half) in staff_geo.items() if x_span[st][0] - sp <= cx <= x_span[st][1] + sp]
        if not near:
            return pos_of(g, box)
        _, mid, half = min(near)
        return int(round((mid - y) / half))

    def glyphs(g):
        """(codepoint, x, y in SVG units) of the group's SMuFL glyphs."""
        out_ = []
        for u in g.iter(SVG + "use"):
            t = re.findall(r"[-\d.]+", u.get("transform", ""))
            if len(t) >= 2:
                out_.append((u.get(HREF, "")[1:5], float(t[0]), float(t[1])))
        return out_

    for g in P.groups():
        c = g.get("class").split()[0]
        m = by_id.get(g.get("id"))
        if c == "note":
            box = P.box(g)
            if box is None or m is None:
                continue
            ch = _up(m, parent, "chord")
            src = ch if ch is not None and parent.get(m) is ch else m
            dur = m.get("dur") or src.get("dur")
            if dur not in DUR:
                continue
            # the note's own MEI attributes, as the released detector's labels have them: a chord's stem and dots
            # stay on the chord (<na> on its notes), and a stem the encoding leaves implicit is <na>
            attrs = {}
            if m.get("stem.dir") in ("up", "down"):
                attrs["stem.dir"] = m.get("stem.dir")
            if m.get("dots") and m.get("dots") != "0":
                attrs["dots"] = m.get("dots")
            grace = m.get("grace") or src.get("grace")
            if grace:
                attrs["grace"] = grace
            add(g, f"note_{DUR[dur]}", box, attrs=attrs, staff_position=pos_of(g, box), voice_slot=voice_of(g))
        elif c == "rest":
            box = P.box(g)
            if box is None or m is None or m.get("dur") not in DUR:
                continue
            attrs = {"dots": m.get("dots")} if m.get("dots") and m.get("dots") != "0" else {}
            add(g, f"rest_{DUR[m.get('dur')]}", box, attrs=attrs, staff_position=rest_pos(g, box),
                voice_slot=voice_of(g))
        elif c == "mRest":
            box = P.box(g)
            if box is not None:
                add(g, "mRest_measure", box, staff_position=pos_of(g, box), voice_slot=voice_of(g))
        elif c == "accid":
            if m is not None and m.get("accid") in ACCID:
                add(g, f"accid_{ACCID[m.get('accid')]}")
        elif c == "dots":
            # one box per row of dots (a chord's dots are one group, one row per note), padded by 0.2 sp a side
            # as the released labels are (a 0.4 sp dot in a 0.8 sp box)
            rows = {}
            for el in g.iter(SVG + "ellipse"):
                cx_, cy_, r_ = float(el.get("cx")), float(el.get("cy")), float(el.get("rx"))
                key = next((k for k in rows if abs(k - cy_) < 0.25 * P.sp_units), cy_)
                rows.setdefault(key, []).append((cx_ - r_, cy_ - r_, cx_ + r_, cy_ + r_))
            pad = 0.2 * P.sp_units
            for k, bs in rows.items():
                b = P.px([min(b[0] for b in bs) - pad, min(b[1] for b in bs) - pad, max(b[2] for b in bs) + pad,
                          max(b[3] for b in bs) + pad])
                add(g, f"dots_{len(bs)}", b)
        elif c == "artic":
            if m is not None and m.get("artic"):
                add(g, f"artic_{m.get('artic').split()[0]}")
        elif c == "clef":
            G = glyphs(g)
            st = P.ancestor(g, "staff")
            if not G or st is None or st not in bottom:
                continue
            cp, _, y = G[0]
            if cp in CLEF_GLYPH:
                shape, suf = CLEF_GLYPH[cp]
                line = "" if shape in ("perc", "TAB5") else str(1 + int(round((bottom[st] - y) / P.sp_units)))
                add(g, f"clef_{shape}{line}{suf}")
        elif c == "meterSig":
            G = glyphs(g)
            if any(cp == "E08A" for cp, _, _ in G):
                add(g, "meterSig_4_4"); continue
            if any(cp == "E08B" for cp, _, _ in G):
                add(g, "meterSig_2_2"); continue
            digits = [(y, x, int(cp[3], 16)) for cp, x, y in G if "E080" <= cp <= "E089"]
            ys = sorted({y for y, _, _ in digits})
            if len(ys) == 2 and len(digits) == len(G):
                num = lambda yy: "".join(str(d) for y_, _, d in sorted(digits, key=lambda t: t[1]) if y_ == yy)  # noqa: E731
                add(g, f"meterSig_{num(ys[0])}_{num(ys[1])}")
            else:
                add(g, "meterSig_x")
        elif c == "keySig":
            G = glyphs(g)
            nf, ns = sum(cp == "E260" for cp, _, _ in G), sum(cp == "E262" for cp, _, _ in G)
            if nf and not ns:
                add(g, f"keySig_{nf}f")
            elif ns and not nf:
                add(g, f"keySig_{ns}s")
        elif c in ("tie", "slur"):
            add(g, "curve")
        elif c == "hairpin":
            if m is not None:
                add(g, f"hairpin_{'cres' if m.get('form') == 'cres' else 'dim' if m.get('form') == 'dim' else 'x'}")
        elif c == "dynam":
            txt = "".join(m.itertext()).strip() if m is not None else ""
            add(g, f"dynam_{txt}" if f"dynam_{txt}" in classes else "dynam")
        elif c == "octave":
            if m is not None:
                add(g, f"octave_{m.get('dis')}{'a' if m.get('dis.place') == 'above' else 'b'}")
        elif c == "ending":
            n = (m.get("n") or "x") if m is not None else "x"
            add(g, f"ending_{n if n.isdigit() else 'x'}")
        elif c == "tuplet":
            if m is not None and m.get("num"):
                add(g, f"tuplet_{m.get('num')}")
        elif c in PLAIN:
            add(g, c)
    return out, staves, sp


def tremolo_strokes(svg: str, png_width: int):
    """{svg id: strokes} for every bTrem (its SMuFL glyph) and fTrem (its beam polygons)."""
    P = Page(svg, png_width)
    out = {}
    for g in P.groups("bTrem"):
        glyph = next((u.get(HREF)[1:5] for u in g.iter(SVG + "use") if u.get(HREF, "")[1:5] in GLYPH_STROKES), None)
        out[g.get("id")] = GLYPH_STROKES.get(glyph, 0)
    for g in P.groups("fTrem"):
        out[g.get("id")] = sum(1 for p in g if p.tag == SVG + "polygon")
    return out
