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
TEST_DIR = Path("/Users/iftekharanwar/Desktop/hackathondata/test_data/test_data")
ARTIFACTS_DIR = PACKAGE_ROOT / "artifacts"

# Reuse cached features from industry_av_model
INDUSTRY_AV_ARTIFACTS = PROJECT_ROOT / "industry_av_model" / "artifacts"
INDUSTRY_AV_DEEP_ARTIFACTS = PROJECT_ROOT / "industry_av_model" / "artifacts_deep"

# Feature extraction
AUDIO_SR = 16000
VIDEO_SAMPLE_EVERY = 8  # must match industry_av_model cache

# CV
N_SPLITS = 5

# L0 model configs
XGB_BINARY_PARAMS = dict(
    n_estimators=700,
    max_depth=5,
    learning_rate=0.035,
    min_child_weight=4,
    subsample=0.85,
    colsample_bytree=0.85,
    gamma=0.12,
    reg_alpha=0.25,
    reg_lambda=2.0,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=4,
)

XGB_MULTI_PARAMS = dict(
    n_estimators=720,
    max_depth=5,
    learning_rate=0.035,
    min_child_weight=4,
    subsample=0.85,
    colsample_bytree=0.85,
    gamma=0.12,
    reg_alpha=0.25,
    reg_lambda=2.0,
    objective="multi:softprob",
    eval_metric="mlogloss",
    tree_method="hist",
    n_jobs=4,
)

ET_PARAMS = dict(
    n_estimators=900,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    n_jobs=4,
)

LGBM_BINARY_PARAMS = dict(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.04,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_alpha=0.2,
    reg_lambda=1.5,
    min_child_samples=10,
    objective="binary",
    metric="binary_logloss",
    n_jobs=4,
    verbose=-1,
)

LGBM_MULTI_PARAMS = dict(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.04,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_alpha=0.2,
    reg_lambda=1.5,
    min_child_samples=10,
    objective="multiclass",
    metric="multi_logloss",
    n_jobs=4,
    verbose=-1,
)
