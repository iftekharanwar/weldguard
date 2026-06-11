"""Central configuration for WeldGuard."""
from pathlib import Path

# ── Paths ──
PROJECT_ROOT = Path(__file__).parent.parent
DATA_ROOT = Path("/Users/iftekharanwar/Desktop/hackathondata/hackathon data")
GOOD_WELD_DIR = DATA_ROOT / "good_weld"
DEFECT_WELD_DIR = DATA_ROOT / "defect-weld"

ARTIFACTS_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = ARTIFACTS_DIR / "splits"
FEATURES_DIR = ARTIFACTS_DIR / "features"
MODELS_DIR = ARTIFACTS_DIR / "models"

# ── Random seed ──
SEED = 42

# ── Label system ──
DEFECT_LABELS = {
    "00": "good_weld",
    "01": "excessive_penetration",
    "02": "burn_through",
    "06": "overlap",
    "07": "lack_of_fusion",
    "08": "excessive_convexity",
    "11": "crater_cracks",
}

# Submission mapping — codes are identical to training codes (no code 04)
SUBMISSION_MAP = {
    "00": "00",
    "01": "01",
    "02": "02",
    "06": "06",
    "07": "07",
    "08": "08",
    "11": "11",
}

VALID_SUBMISSION_CODES = {"00", "01", "02", "06", "07", "08", "11"}

# ── Sensor CSV columns ──
SENSOR_NUMERIC_COLS = [
    "Pressure",
    "CO2 Weld Flow",
    "Feed",
    "Primary Weld Current",
    "Wire Consumed",
    "Secondary Weld Voltage",
]

# ── Video specs ──
VIDEO_FPS = 31
VIDEO_WIDTH = 960
VIDEO_HEIGHT = 600
THERMAL_HOT_THRESH = 200
THERMAL_WARM_THRESH = 100
NUM_SAMPLE_FRAMES = 16
THERMAL_SAMPLE_EVERY = 20  # must match training extraction rate

# ── Audio specs ──
AUDIO_SR_ORIGINAL = 16000
AUDIO_SR_PANNS = 32000

# ── Config-invariant thermal features ──
# These features are ratios, relative measures, and pattern-based — they generalize
# across welding configs unlike absolute features (pool area, bbox size, centroid).
ROBUST_THERMAL_FEATURES = [
    # Pixel ratios (camera-independent)
    "th_hot_pixel_ratio_mean", "th_hot_pixel_ratio_std", "th_hot_pixel_ratio_max",
    "th_hot_pixel_ratio_min", "th_hot_pixel_ratio_median",
    "th_warm_pixel_ratio_mean", "th_warm_pixel_ratio_std", "th_warm_pixel_ratio_max",
    "th_warm_pixel_ratio_min", "th_warm_pixel_ratio_median",
    # Pool shape ratios
    "th_pool_aspect_ratio_mean", "th_pool_aspect_ratio_std", "th_pool_aspect_ratio_max",
    "th_pool_aspect_ratio_min", "th_pool_aspect_ratio_median",
    # Pool symmetry
    "th_pool_symmetry_mean", "th_pool_symmetry_std", "th_pool_symmetry_max",
    "th_pool_symmetry_min", "th_pool_symmetry_median",
    # Stability metrics
    "th_pool_area_cv", "th_duty_cycle",
    # Thermal gradients (edge sharpness — shape-invariant)
    "th_thermal_gradient_mean", "th_thermal_gradient_std", "th_thermal_gradient_max",
    "th_thermal_gradient_min", "th_thermal_gradient_median",
    # Spatter (count-based — config-invariant)
    "th_spatter_count_mean", "th_spatter_count_std", "th_spatter_count_max",
    "th_spatter_count_min", "th_spatter_count_median",
    # Anomaly counts
    "th_anomaly_count", "th_area_spike_count", "th_spatter_anomaly_count",
    "th_asymmetry_count",
    # Rate-of-change (relative dynamics)
    "th_pool_area_diff_mean", "th_pool_area_diff_std", "th_pool_area_diff_max",
]
