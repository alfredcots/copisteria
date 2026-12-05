"""End to end on generated pages: each page read by the detector in use (COPISTERIA_DETECTOR), the front end, the
evidence model and the writer; the <tremolo> marks written are compared with the page's truth (its labels' bTrem /
fTrem and their strokes), and the notes written with the notes labelled.

    COPISTERIA_DETECTOR=... [COPISTERIA_TREMOLO_DETECTOR=...] python -m copisteria.detector.synth.e2e OUT_DIR \
        LABELS.json [LABELS.json ...]
"""
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image

from ... import read, write
from ...paths import EVIDENCE, detector, tremolo_detector
from ...pipeline import detections
from ...revise import read_revised


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    model = read.load_model(str(EVIDENCE))
    tag = detector()[1] + (f"+{tremolo_detector().stem}" if tremolo_detector() else "")
    tot = Counter()
    for lf in sys.argv[2:]:
        lf = Path(lf)
        L = json.loads(lf.read_text())
        png = lf.parent.parent / "pages" / f"{lf.stem}.png"
        want = Counter()
        for e in L["elements"]:
            n = L["meta"]["strokes"].get(e.get("id") or "", 0)
            if e["type"] == "bTrem":
                want[("single", str(n))] += 1
            elif e["type"] == "fTrem":
                want[("start", str(n))] += 1; want[("stop", str(n))] += 1
        n_notes = sum(1 for e in L["elements"] if e["type"] == "note" and not (e.get("attrs") or {}).get("grace"))
        try:
            dets = detections(png)
            im = Image.open(png).convert("L")
            rd = read_revised(dets, im.width, im.height, model, image=im)
            xml = write.write(rd, image=im)
        except Exception as ex:
            print(lf.stem, "failed", type(ex).__name__, ex); tot["failed"] += 1; continue
        (out / f"{lf.stem}.{tag}.musicxml").write_text(xml)
        root = ET.fromstring(xml.split("\n", 2)[2])
        got = Counter()
        notes = 0
        for nt in root.iter("note"):
            if nt.find("rest") is None and nt.find("grace") is None:
                notes += 1
            t = nt.find("notations/ornaments/tremolo")
            if t is not None:
                got[(t.get("type"), t.text)] += 1
        kinds = lambda c, k: sum(v for (t, _), v in c.items() if t in k)          # noqa: E731
        hit = got & want
        tot["want"] += sum(want.values()); tot["got"] += sum(got.values()); tot["hit"] += sum(hit.values())
        tot["want_b"] += kinds(want, ("single",)); tot["hit_b"] += kinds(hit, ("single",)); tot["got_b"] += kinds(got, ("single",))
        tot["want_f"] += kinds(want, ("start", "stop")); tot["hit_f"] += kinds(hit, ("start", "stop"))
        tot["got_f"] += kinds(got, ("start", "stop"))
        # marks on the right notes, whatever the stroke count
        by_kind = lambda c: sum((Counter({t: v}) for (t, _), v in c.items()), Counter())   # noqa: E731
        anyhit = sum((by_kind(got) & by_kind(want)).values())
        tot["hit_any"] += anyhit
        tot["notes_lab"] += n_notes; tot["notes_written"] += notes
        print(lf.stem, f"truth {sum(want.values())} written {sum(got.values())} right {sum(hit.values())} "
              f"(kind {anyhit})  notes {notes}/{n_notes}", flush=True)
    r = lambda a, b: tot[a] / max(1, tot[b])                                        # noqa: E731
    print("total", dict(tot))
    print(f"[{tag}] tremolo recall {r('hit', 'want'):.3f} precision {r('hit', 'got'):.3f} | kind only recall "
          f"{r('hit_any', 'want'):.3f} | bTrem R {r('hit_b', 'want_b'):.3f} P {r('hit_b', 'got_b'):.3f} | fTrem R "
          f"{r('hit_f', 'want_f'):.3f} P {r('hit_f', 'got_f'):.3f} | notes written / labelled {r('notes_written', 'notes_lab'):.3f}")


if __name__ == "__main__":
    main()
