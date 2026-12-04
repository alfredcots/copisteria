"""One index over several generator runs (copisteria.detector.synth.pages), for the exporter.

    python -m copisteria.detector.synth.merge ROOT INDEX.jsonl RUN [RUN ...]

Each RUN is a directory under ROOT that a generator wrote; its rows go to INDEX.jsonl as <RUN>/labels/<id>.json and
<RUN>/pages/<id>.png, the three-part paths the exporter maps onto its data root (ROOT).
"""
import json
import sys
from pathlib import Path


def main():
    root, out, runs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    n = 0
    with out.open("w") as f:
        for d in runs:
            for line in (root / d / "index.jsonl").read_text().splitlines():
                r = json.loads(line)
                r["labels"], r["image"] = f"{d}/{r['labels']}", f"{d}/{r['image']}"
                f.write(json.dumps(r) + "\n")
                n += 1
    print(f"{n} pages -> {out}")


if __name__ == "__main__":
    main()
