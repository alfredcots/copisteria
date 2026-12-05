#!/usr/bin/env bash
# Fine-tune a released detector (copista-28m by default) to find tremolo abbreviations (bTrem, fTrem), from start to
# end: weights, PDMX, synthetic pages, export, fine-tune, and a before / after read of validation pages.
#
#   scripts/finetune-tremolo.sh WORK_DIR
#
# Settings (environment): PAGES=3000 pages to make, STEPS=6000 fine-tuning steps, JOBS page generators at once
# (default: half the cores), DETECTOR=28m|2m, DEVICE=cuda|mps|cpu (default: the first there is), PYTHON=python3.
#
# Every stage is skipped when its output is there, so the script can be run again after a stop and goes on where
# it was. On a Mac: `brew install cairo` first (cairosvg draws the pages with it). Nothing is deleted.
set -euo pipefail

WORK=$(mkdir -p "${1:?usage: $0 WORK_DIR}" && cd "$1" && pwd)
REPO=$(cd "$(dirname "$0")/.." && pwd)
PAGES=${PAGES:-3000}
STEPS=${STEPS:-6000}
DETECTOR=${DETECTOR:-28m}
CORES=$( (sysctl -n hw.ncpu 2>/dev/null || nproc) )
JOBS=${JOBS:-$(( CORES / 2 > 1 ? CORES / 2 : 1 ))}
PYTHON=${PYTHON:-python3}
case "$DETECTOR" in
  28m) WEIGHTS=models/small/v7_obj-recall-30m_best.pt; HF=kobimusic/copista-28m ;;
  2m)  WEIGHTS=models/small/v7_obj-recall_best.pt;     HF=kobimusic/copista-2m ;;
  *) echo "DETECTOR is 28m or 2m"; exit 1 ;;
esac
[ "$(uname)" = Darwin ] && [ -d /opt/homebrew/lib ] && export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}
export PYTORCH_ENABLE_MPS_FALLBACK=1          # an op Apple's GPU lacks runs on the CPU instead of stopping the run
say() { echo "== $(date +%H:%M) $*"; }
cd "$REPO"

say "1/7 Python environment in $WORK/venv"
if [ ! -x "$WORK/venv/bin/python" ]; then
  "$PYTHON" -m venv "$WORK/venv"
  "$WORK/venv/bin/pip" install -q --upgrade pip
  "$WORK/venv/bin/pip" install -q -e "$REPO[synth]" huggingface_hub
fi
PY="$WORK/venv/bin/python"
"$PY" -c "import cairosvg, verovio, torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| mps', torch.backends.mps.is_available())"

say "2/7 weights"
for f in "$WEIGHTS" models/small/v7_obj-recall-30m_best.pt models/evidence-2m.pt; do
  if [ ! -f "$f" ]; then
    "$WORK/venv/bin/hf" download kobimusic/copista-28m --include "*.pt" --local-dir models
    [ "$DETECTOR" = 2m ] && "$WORK/venv/bin/hf" download "$HF" --include "*.pt" --local-dir models
    break
  fi
done

say "3/7 PDMX (zenodo.org/records/15571083, about 2.5 GB)"
mkdir -p "$WORK/pdmx"
[ -f "$WORK/pdmx/PDMX.csv" ] || curl -L --fail -o "$WORK/pdmx/PDMX.csv" "https://zenodo.org/records/15571083/files/PDMX.csv?download=1"
if [ ! -d "$WORK/pdmx/mxl" ]; then
  [ -f "$WORK/pdmx/mxl.tar.gz" ] || curl -L --fail -o "$WORK/pdmx/mxl.tar.gz" "https://zenodo.org/records/15571083/files/mxl.tar.gz?download=1"
  tar -xzf "$WORK/pdmx/mxl.tar.gz" -C "$WORK/pdmx"
fi
[ -f "$WORK/pool.txt" ] || "$PY" -m copisteria.detector.synth.pool "$WORK/pdmx" "$WORK/pool.txt"

say "4/7 $PAGES synthetic pages, $JOBS generators at once (log: $WORK/gen/<run>.log)"
mkdir -p "$WORK/gen"
per=$(( (PAGES + JOBS - 1) / JOBS ))
runs=()
for i in $(seq 1 "$JOBS"); do
  run="r$i"; runs+=("$run")
  (
    for attempt in $(seq 1 50); do                  # Verovio can crash on a score: start again past it
      OMP_NUM_THREADS=2 "$PY" -m copisteria.detector.synth.pages "$WORK/gen/$run" "$WORK/pool.txt" "$per" \
        --seed $(( 100 + i )) >> "$WORK/gen/$run.log" 2>&1 && break
      echo "restart $attempt" >> "$WORK/gen/$run.log"
    done
  ) &
done
wait
"$PY" -m copisteria.detector.synth.merge "$WORK/gen" "$WORK/gen/index.jsonl" "${runs[@]}"

say "5/7 export"
[ -f "$WORK/export/meta/val.jsonl" ] || "$PY" -m copisteria.detector.small.export "$WORK/gen/index.jsonl" "$WORK/gen" \
  "$WORK/export" --taxonomy models/yolo_v7_taxonomy.json --min-count 0

OUT="$WORK/ft-$DETECTOR"
CKPT="$OUT/copista-$DETECTOR-trem.pt"
say "6/7 fine-tune $DETECTOR, $STEPS steps (log: $OUT.log, $OUT/log.jsonl)"
# written to a file, not through a pipe: a fine-tune killed from outside leaves its DataLoader workers behind holding
# a pipe open, and the script would wait on it for ever
if [ ! -f "$CKPT" ]; then
  "$PY" -m copisteria.detector.small.finetune --weights "$WEIGHTS" --data "$WORK/export" --out "$OUT" \
    --steps "$STEPS" --val-every 1000 ${DEVICE:+--device "$DEVICE"} >> "$OUT.log" 2>&1
  cp "$OUT/best.pt" "$CKPT"
fi

say "7/7 before / after: validation pages read to MusicXML"
"$PY" - "$WORK" <<'EOF'
import json, random, sys
from pathlib import Path
work = Path(sys.argv[1])
src = {json.loads(l)["src"] for l in open(work / "export/meta/val.jsonl")}
labs = sorted(f for f in (work / "gen").glob("*/labels/*.json") if json.loads(f.read_text())["meta"]["mxl"] in src)
random.Random(0).shuffle(labs)
plain = {f: json.loads(f.read_text())["meta"]["plain"] for f in labs}
pick = [f for f in labs if not plain[f]][:30] + [f for f in labs if plain[f]][:10]
(work / "val_pages.txt").write_text("\n".join(map(str, pick)) + "\n")
EOF
for det in "$DETECTOR" "$CKPT"; do
  name=$(basename "$det" .pt)
  [ -f "$WORK/e2e-$name.log" ] || COPISTERIA_DETECTOR="$det" "$PY" -m copisteria.detector.synth.e2e "$WORK/e2e" \
    $(cat "$WORK/val_pages.txt") 2>&1 | grep -v "^\[Warning\]" > "$WORK/e2e-$name.log"
  tail -1 "$WORK/e2e-$name.log"
done
say "done. Detector: $CKPT  (use it with COPISTERIA_DETECTOR=$CKPT)"
