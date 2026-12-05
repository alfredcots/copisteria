"""Where the reader finds its files: the repository's models/ folder (run from the repository's root, installed
editable)."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "models"
EVIDENCE = MODELS / "evidence-2m.pt"                          # the evidence model (kobimusic/copisteria)
# the v7 symbol detectors (kobimusic/copisteria): size -> (weights, tag of the page caches they write)
DETECTORS = {
    "28m": (MODELS / "small" / "v7_obj-recall-30m_best.pt", "v7"),         # copista-28m, the default
    "2m": (MODELS / "small" / "v7_obj-recall_best.pt", "v7small"),         # copista-2m
}
DETECTOR = DETECTORS["28m"][0]


def detector() -> tuple[Path, str]:
    """(weights, cache tag) of the detector in use: COPISTERIA_DETECTOR = 28m (default), 2m, or a weights file of the same
    taxonomy (cached under its file name)."""
    name = os.environ.get("COPISTERIA_DETECTOR", "28m")
    if name in DETECTORS:
        return DETECTORS[name]
    p = Path(name)
    return p, p.stem


TREMOLO_CLASSES = ("bTrem", "fTrem")


def tremolo_detector() -> Path | None:
    """A second detector the tremolo abbreviations are taken from (COPISTERIA_TREMOLO_DETECTOR = a weights file of the
    same taxonomy, e.g. a fine-tune that finds them), the rest of the page staying the main detector's; None: unset."""
    name = os.environ.get("COPISTERIA_TREMOLO_DETECTOR")
    return Path(name) if name else None


def require(path: str | Path) -> Path:
    """``path`` if the weights file is there; otherwise a FileNotFoundError that says where they come from, instead
    of the traceback torch.load gives for a missing file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"weights not found: {path}\n"
            f"They are not in the repository. From its root: "
            f"hf download kobimusic/copista-28m --include \"*.pt\" --local-dir models   (copista-2m: kobimusic/copista-2m); "
            f"see models/README.md.")
    return path
