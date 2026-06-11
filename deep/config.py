from __future__ import annotations

from pathlib import Path

SEED = 42
GOOD_CODE = "00"
VALID_CODES = ("00", "01", "02", "06", "07", "08", "11")

DEFECT_LABELS = {
    "00": "good_weld",
    "01": "excessive_penetration",
    "02": "burn_through",
    "06": "overlap",
    "07": "lack_of_fusion",
    "08": "excessive_convexity",
    "11": "crater_cracks",
}

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
DEFAULT_DATA_ROOT = Path("/Users/iftekharanwar/Desktop/hackathondata/hackathon data")
DEFAULT_ARTIFACTS_DIR = PACKAGE_ROOT / "artifacts"

# Feature extraction defaults
AUDIO_SR = 16000
VIDEO_SAMPLE_EVERY = 8

# Model defaults
N_SPLITS = 5
BINARY_MODEL_WEIGHTS = (0.62, 0.38)  # (xgb, extra-trees)
MULTI_MODEL_WEIGHTS = (0.60, 0.40)   # (xgb, extra-trees)
