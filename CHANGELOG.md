# Changelog

## Unreleased

- Tremolo detector: `COPISTERIA_TREMOLO_DETECTOR=<checkpoint>` (`--tremolo-detector`) takes the page's bTrem / fTrem
  from a second detector, read at the main one's size, and every other symbol from the main detector. A fine-tune on
  synthetic pages finds the tremolos but drifts on other classes (copista-28m-trem lost confidence in measure boxes on
  a scan, enough to merge two systems); this way only its tremolos reach the page.
- Writer, tremolos: a bTrem's ink count stands only within one stroke of what its box's height holds, else the box's
  (on a coarse scan a stem run into the strokes read as five); at most four strokes; an fTrem with no second note,
  over one head, is a bTrem (a whole note's strokes look like floating beams); a tremolo needs the detector's
  confidence 0.35, not 0.5 (real strokes on a scan came out at 0.4-0.6).
- Writer: tremolo abbreviations. A bTrem symbol goes to the note whose stem its strokes cross and an fTrem to the two
  notes whose stems its beams float between; they are written as `<tremolo type="single|start|stop">`, the strokes
  counted on the ink, and an fTrem's two notes as time-modification 2:1 (each lasts half its written value). The
  evidence model never saw a real tremolo (it puts 7-10 nats against every one), so for these two families the
  detector's own reading stands. The released detectors do not yet find these symbols (bTrem and fTrem had no boxes
  in their validation set), so this takes effect with a detector that does.
- Detector training: `copisteria.detector.synth` makes training pages with tremolos (Verovio renders of MusicXML
  scores such as PDMX's, bTrem / fTrem written into passages, varied engraving, scan-like degradation), labelled from
  the SVG with the released labels' conventions and by copista-28m where the SVG has no such box;
  `copisteria.detector.small.finetune` fine-tunes a released detector on them (frozen BatchNorm, L2 pull toward the
  released weights, EMA) into a checkpoint the reader takes as `COPISTERIA_DETECTOR=<file>`.
  `scripts/finetune-tremolo.sh WORK_DIR` runs it all (weights, PDMX, pages, export, fine-tune, a before / after
  read), on CUDA, Apple silicon (MPS) or CPU.
- Writer: a tie is kept only where the page agrees: a curve between its heads, or nothing against it (#7).
- Scan: a PDF page set upright by `/Rotate` is read as the page shows it (#5).
- Writer and front end, choral scores (#2): a part that enters late gives its staves in its first bar; a system that
  hides staves is placed among the fullest system's by what its staves say; a system's opening line is found past a
  brace the paper's noise joined to its staff, and when too pale for the ink mask.
- Missing weights or poppler-utils now give an error that says what to fetch or install.
- CI runs the tests on push and pull request.

## 1.3.4 (2026-10-10)

- Detector size: the ink's staff space is checked against a first read's measure boxes.

Earlier releases: see the git history.
