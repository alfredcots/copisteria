"""The synthetic pages' labels keep the released detector's conventions (measured against copista-28m on PDMX pages):
a note carries its own MEI attributes (a chord's stem and dots stay <na> on its notes), voice_slot is the layer's rank
on its staff, a rest sits where its glyph's origin does, a dot's box is padded to 0.8 staff space, clef / key / time
come from their glyphs, and bTrem / fTrem have their own classes."""
import json

import pytest

verovio = pytest.importorskip("verovio")

from copisteria.detector.synth.labels import elements, tremolo_strokes  # noqa: E402
from copisteria.paths import MODELS  # noqa: E402

TAX = json.loads((MODELS / "yolo_v7_taxonomy.json").read_text())["classes"]
OPTS = {"pageWidth": 2100, "pageHeight": 2970, "adjustPageHeight": False, "breaks": "auto", "footer": "none",
        "header": "none", "svgBoundingBoxes": True}
MEI = """<?xml version="1.0" encoding="UTF-8"?>
<mei xmlns="http://www.music-encoding.org/ns/mei" meiversion="5.0"><music><body><mdiv><score>
<scoreDef><staffGrp><staffDef n="1" lines="5" clef.shape="G" clef.line="2" keysig="2s" meter.count="3" meter.unit="4"/>
</staffGrp></scoreDef>
<section><measure n="1"><staff n="1">
  <layer n="1"><note xml:id="n1" dur="4" pname="e" oct="5" stem.dir="down" dots="1"/><note xml:id="n2" dur="8" pname="d" oct="5" stem.dir="down"/>
    <chord xml:id="c1" dur="4" stem.dir="up"><note xml:id="n3" pname="g" oct="4"/><note xml:id="n4" pname="b" oct="4"/></chord></layer>
  <layer n="3"><rest xml:id="r1" dur="2" dots="1"/></layer>
</staff></measure>
<measure n="2"><staff n="1"><layer n="1"><rest xml:id="r2" dur="1"/></layer></staff></measure>
<measure n="3"><staff n="1"><layer n="1"><bTrem xml:id="b1"><note xml:id="n5" dur="2" pname="a" oct="4" stem.mod="3slash"/></bTrem>
  <fTrem xml:id="f1" unitdur="16"><note xml:id="n6" dur="4" pname="c" oct="5"/><note xml:id="n7" dur="4" pname="e" oct="5"/></fTrem></layer></staff></measure>
</section></score></mdiv></body></music></mei>"""


@pytest.fixture(scope="module")
def page():
    tk = verovio.toolkit()
    tk.setOptions(OPTS)
    assert tk.loadData(MEI)
    svg = tk.renderToSVG(1)
    els, staves, sp = elements(svg, tk.getMEI(), 2480, TAX)      # the MEI with every id Verovio gave
    return {e["id"]: e for e in els if e["id"]}, els, staves, sp, svg


def test_notes_carry_their_own_attributes(page):
    by, *_ = page
    assert (by["n1"]["type"], by["n1"]["subtype"], by["n1"]["staff_position"]) == ("note", "quarter", 3)     # E5: three steps over B4
    assert by["n1"]["attrs"] == {"stem.dir": "down", "dots": "1"}
    assert by["n3"]["attrs"] == {} and by["n4"]["attrs"] == {}         # the chord's stem is the chord's
    assert by["n1"]["voice_slot"] == "1" and by["r1"]["voice_slot"] == "2"   # layers 1 and 3: first and second


def test_a_rest_is_where_its_glyph_hangs(page):
    by, *_ = page
    assert by["r2"]["subtype"] == "whole" and by["r2"]["staff_position"] == 2     # from line 4


def test_glyph_classes_and_padded_dots(page):
    _, els, staves, sp, _ = page
    names = {f"{e['type']}_{e['subtype']}" if e["subtype"] else e["type"] for e in els}
    assert {"clef_G2", "keySig_2s", "meterSig_3_4", "bTrem", "fTrem", "flag"} <= names
    dots = [e for e in els if e["type"] == "dots"]
    assert dots and all(abs(e["bbox"][2] - 0.8 * sp) < 0.1 * sp for e in dots)
    assert len(staves) == 1 and len(staves[0]["lines"]) == 5


def test_tremolo_strokes(page):
    *_, svg = page
    assert tremolo_strokes(svg, 2480) == {"b1": 3, "f1": 2}
