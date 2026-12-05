"""Tremolo abbreviations: a bTrem's strokes and an fTrem's floating beams to their notes, as MusicXML <tremolo>."""
import xml.etree.ElementTree as ET
from fractions import Fraction

import numpy as np
from PIL import Image

from copisteria import front, write
from copisteria.read import Reading

from .test_front_write import det, staff_row

REAL = {"p": 1.0, "det": 1.0, "ev": 0}


def _note_tok(cls, pos=0):
    return {"real": REAL, "cls": {"v": cls}, "dots": {"v": 0}, "pos": {"v": pos}, "voice": {"v": 1},
            "tup": {"v": "none"}, "alter": {"v": 0}, "grace": {"v": "none"}, "chord": 0.0, "tie": 0.0}


def _write(dets, image=None, conf=None):
    """One staff (staff space 10 px, lines at y 100-140), every detection read as the detector has it (``conf``:
    class -> the detector's confidence in it, 1 for the rest)."""
    L = front.build(dets, 300, 300)
    tok = {}
    for s in L.syms:
        if s.fam == "measure":
            tok[s.i] = {"real": REAL, "cls": {"v": "measure"}, "key": {"v": 0}, "time": {"v": "4/4"},
                        "clef": {"v": "G2"}}
        elif s.fam in ("note", "rest"):
            tok[s.i] = _note_tok(s.cls)
        else:
            c = (conf or {}).get(s.cls, 1.0)
            tok[s.i] = {"real": {"p": c, "det": c, "ev": 0}, "cls": {"v": s.cls}}
    xml = write.write(Reading(layout=L, tok=tok), image=image)
    return ET.fromstring(xml.split("\n", 2)[2])


def _head(x, typ="quarter", stem="up"):
    return det(f"note_{typ}", (x - 5, 115, x + 5, 125), staff_position=0, stem_dir=stem)


def _tremolos(root):
    return [(t.get("type"), t.text) if (t := n.find("notations/ornaments/tremolo")) is not None else None
            for n in root.findall(".//note")]


def test_a_btrem_goes_to_the_note_whose_stem_it_crosses():
    xs = (40, 80, 120, 160)
    dets = staff_row(100, [0, 200]) + [det("meterSig_4_4", (10, 100, 20, 140))] + [_head(x) for x in xs]
    dets.append(det("bTrem", (79, 76, 91, 100)))                    # across the second note's stem (x 85), over it
    root = _write(dets)
    assert _tremolos(root) == [None, ("single", "3"), None, None]     # no page: as many as its box is tall for
    assert [n.findtext("duration") for n in root.findall(".//note")] == ["1"] * 4    # it does not change the time


def _page(strokes, stem_x=85):
    """A white page with the staff, a head at x 80 and its stem up, and strokes (rows) across the stem."""
    a = np.full((300, 300), 255, np.uint8)
    for y in range(100, 141, 10):
        a[y, 0:200] = 0
    a[115:125, 75:85] = 0
    a[78:120, stem_x:stem_x + 1] = 0
    for y0, y1 in strokes:
        a[y0:y1, 79:92] = 0
    return Image.fromarray(a)


def test_the_strokes_are_counted_on_the_page():
    base = staff_row(100, [0, 200]) + [det("meterSig_4_4", (10, 100, 20, 140)), _head(80)]
    for top, strokes, n in ((84, [(86, 91)], "1"), (82, [(84, 89), (92, 97)], "2"),
                            (76, [(81, 86), (88, 93), (95, 100)], "3"),
                            (82, [(84, 97)], "2"),                  # two strokes run together
                            (76, [(84, 89), (92, 97)], "2")):      # a box tall for three, the ink shows two
        dets = base + [det("bTrem", (78, top, 93, 101))]
        assert _tremolos(_write(dets, image=_page(strokes))) == [("single", n)]


def test_an_ftrem_halves_its_notes_and_marks_both():
    dets = staff_row(100, [0, 200]) + [det("meterSig_4_4", (10, 100, 20, 140))]
    dets += [_head(50, "half"), _head(110, "half"), _head(160, "half")]
    dets.append(det("fTrem", (60, 86, 100, 101)))                   # floating between the stems at x 55 and 115
    root = _write(dets)
    notes = root.findall(".//note")
    assert _tremolos(root) == [("start", "3"), ("stop", "3"), None]
    assert [n.findtext("type") for n in notes] == ["half"] * 3
    div = int(root.findtext(".//divisions"))
    durs = [Fraction(int(n.findtext("duration")), div) for n in notes]
    assert durs == [1, 1, 2]                                         # the pair lasts one half: the bar is full
    assert [n.findtext("time-modification/actual-notes") for n in notes] == ["2", "2", None]
    assert root.find(".//tuplet") is None                           # a 2:1 with no tuplet bracket


def test_rhythm_decoding_keeps_an_ftrems_ratio():
    E = write.Event
    dist = lambda on: {"beat": [0.9 if k == on else 0.1 / 15 for k in range(16)],          # noqa: E731
                       "frac": [0.9 if k == 0 else 0.1 / 47 for k in range(48)], "tup": [0.9, 0.1] + [0.0] * 6}
    a = E(x=10, kind="note", typ="half", dist=dist(0), trem_kind="start", tup=write.FTREM_TUP)
    z = E(x=20, kind="note", typ="half", dist=dist(1), trem_kind="stop", tup=write.FTREM_TUP)
    c = E(x=30, kind="note", typ="half", dist=dist(2))
    write._decode_rhythm([a, z, c])
    assert (a.tup, z.tup) == (write.FTREM_TUP, write.FTREM_TUP)
    assert [round(e.onset, 3) for e in (a, z, c)] == [0, 1, 2]


def test_a_cut_that_leaves_one_note_of_an_ftrem_drops_the_tremolo():
    E = write.Event
    a = E(x=10, kind="note", typ="half", dur=Fraction(1), trem_kind="start", trem_si=7, tup=write.FTREM_TUP)
    z = E(x=20, kind="note", typ="half", dur=Fraction(1), trem_kind="stop", trem_si=7, tup=write.FTREM_TUP)
    out = write._chop([E(x=0, kind="note", typ="half", dur=Fraction(2)), a, z], Fraction(3))
    assert len(out) == 2 and out[1] is a and a.trem_kind == ""


def test_a_btrems_box_checks_the_ink():
    # Verovio's glyphs (1.0, 1.7, 2.4 staff spaces) and a 1909 Durand scan's (2.1 for two, 2.6-3.1 three, 3.4 four)
    assert [write._box_strokes((0, 0, 10, h), 10) for h in (10, 17, 24, 21, 26, 31, 34, 60)] == [1, 2, 3, 2, 3, 3, 4, 4]
    assert write._btrem_strokes(4, 3) == 3 and write._btrem_strokes(5, 3) == 3     # more than the box: the box's
    assert write._btrem_strokes(2, 3) == 2 and write._btrem_strokes(3, 3) == 3     # the box's or one fewer: the ink's
    assert write._btrem_strokes(1, 3) == 3 and write._btrem_strokes(0, 2) == 2     # else, or none seen: the box's


def test_a_lone_ftrem_over_a_head_is_a_single_tremolo():
    dets = staff_row(100, [0, 200]) + [det("meterSig_4_4", (10, 100, 20, 140)), _head(60, "whole"), _head(140, "whole")]
    dets.append(det("fTrem", (54, 80, 66, 104)))                    # beams over the first whole note, no second note
    root = _write(dets)
    assert _tremolos(root) == [("single", "3"), None]
    assert root.find(".//time-modification") is None                # a bTrem keeps its note's value


def test_a_tremolo_needs_the_detectors_confidence():
    dets = staff_row(100, [0, 200]) + [det("meterSig_4_4", (10, 100, 20, 140)), _head(80),
                                      det("bTrem", (79, 76, 91, 100))]
    assert _tremolos(_write(dets, conf={"bTrem": 0.42})) == [("single", "3")]
    assert _tremolos(_write(dets, conf={"bTrem": 0.2})) == [None]
