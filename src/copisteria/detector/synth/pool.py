"""The scores the synthetic pages are rendered from: PDMX's MusicXML files in its ``no_license_conflict`` and
``deduplicated`` subsets, one absolute path a line.

    python -m copisteria.detector.synth.pool PDMX_DIR POOL.txt

PDMX_DIR holds PDMX.csv and mxl/ (from https://zenodo.org/records/15571083: PDMX.csv and mxl.tar.gz, unpacked).
"""
import csv
import sys
from pathlib import Path


def pool(pdmx: Path) -> list[str]:
    csv.field_size_limit(10 ** 9)
    with (pdmx / "PDMX.csv").open(newline="") as f:
        rows = csv.reader(f)
        ix = {c: i for i, c in enumerate(next(rows))}
        ok = {r[ix["mxl"]].removeprefix("./") for r in rows
              if r[ix["subset:no_license_conflict"]] == "True" and r[ix["subset:deduplicated"]] == "True"}
    return sorted(str((pdmx / p).resolve()) for p in ok if (pdmx / p).is_file())


def main():
    pdmx, out = Path(sys.argv[1]), Path(sys.argv[2])
    paths = pool(pdmx)
    out.write_text("\n".join(paths) + "\n")
    print(f"{len(paths)} scores -> {out}")


if __name__ == "__main__":
    main()
