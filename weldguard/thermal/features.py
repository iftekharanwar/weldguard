"""Summarize per-frame thermal features into a fixed-length vector per weld run."""
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import Optional

from weldguard.config import FEATURES_DIR
from weldguard.thermal.processor import process_video, detect_anomaly_frames


# Feature columns to aggregate
THERMAL_COLS = [
    "mean_intensity", "max_intensity", "hot_pixel_ratio", "warm_pixel_ratio",
    "pool_area", "pool_centroid_x", "pool_centroid_y",
    "pool_bbox_width", "pool_bbox_height", "pool_aspect_ratio",
    "pool_symmetry", "thermal_gradient", "spatter_count",
]

# Aggregation functions
AGG_FUNCS = {
    "mean": np.mean,
    "std": np.std,
    "max": np.max,
    "min": np.min,
    "median": np.median,
}


def summarize_thermal_features(frame_features: list[dict]) -> dict:
    """Convert per-frame time-series into fixed-length summary vector."""
    if not frame_features:
        return {f"th_{col}_{agg}": 0.0 for col in THERMAL_COLS for agg in AGG_FUNCS}

    # Filter to active welding frames only (pool_area > 0)
    active = [f for f in frame_features if f.get("pool_area", 0) > 0]
    if not active:
        active = frame_features  # fallback

    summary = {}
    for col in THERMAL_COLS:
        values = np.array([f.get(col, 0) for f in active], dtype=float)
        for agg_name, agg_fn in AGG_FUNCS.items():
            summary[f"th_{col}_{agg_name}"] = float(agg_fn(values)) if len(values) > 0 else 0.0

    # Additional temporal features
    areas = np.array([f.get("pool_area", 0) for f in active], dtype=float)
    if len(areas) > 1:
        # Rate of change (first derivative)
        area_diff = np.diff(areas)
        summary["th_pool_area_diff_mean"] = float(np.mean(area_diff))
        summary["th_pool_area_diff_std"] = float(np.std(area_diff))
        summary["th_pool_area_diff_max"] = float(np.max(np.abs(area_diff)))

        # Stability (coefficient of variation)
        if areas.mean() > 0:
            summary["th_pool_area_cv"] = float(areas.std() / areas.mean())
        else:
            summary["th_pool_area_cv"] = 0.0

        # Duty cycle (fraction of active frames with large pool)
        summary["th_duty_cycle"] = float(np.sum(areas > np.median(areas)) / len(areas))
    else:
        summary["th_pool_area_diff_mean"] = 0.0
        summary["th_pool_area_diff_std"] = 0.0
        summary["th_pool_area_diff_max"] = 0.0
        summary["th_pool_area_cv"] = 0.0
        summary["th_duty_cycle"] = 0.0

    # Anomaly count features
    anomalies = detect_anomaly_frames(frame_features)
    summary["th_anomaly_count"] = len(anomalies)
    summary["th_spatter_anomaly_count"] = sum(1 for a in anomalies if "high_spatter" in a["reasons"])
    summary["th_area_spike_count"] = sum(1 for a in anomalies if "pool_area_spike" in a["reasons"])
    summary["th_area_drop_count"] = sum(1 for a in anomalies if "pool_area_drop" in a["reasons"])
    summary["th_asymmetry_count"] = sum(1 for a in anomalies if "asymmetric_pool" in a["reasons"])

    return summary


def extract_thermal_features_batch(manifest: pd.DataFrame, sample_every: int = 5) -> pd.DataFrame:
    """Extract thermal features for all runs in manifest.

    Args:
        manifest: DataFrame with 'run_id' and 'avi_path' columns
        sample_every: process every Nth frame

    Returns:
        DataFrame with run_id + thermal feature columns
    """
    all_rows = []
    total = len(manifest)

    for i, row in manifest.iterrows():
        run_id = row["run_id"]
        avi_path = row["avi_path"]

        if (i + 1) % 50 == 0 or i == 0:
            print(f"  Thermal [{i+1}/{total}] {run_id}")

        frame_feats = process_video(avi_path, sample_every=sample_every)
        summary = summarize_thermal_features(frame_feats)
        summary["run_id"] = run_id
        all_rows.append(summary)

    df = pd.DataFrame(all_rows)

    # Save
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FEATURES_DIR / "thermal_features.pkl"
    df.to_pickle(out_path)
    print(f"Saved thermal features ({df.shape}) to {out_path}")

    return df


if __name__ == "__main__":
    from weldguard.config import ARTIFACTS_DIR
    manifest = pd.read_csv(ARTIFACTS_DIR / "manifest.csv")
    # Test on first 5 samples
    test_manifest = manifest.head(5)
    features = extract_thermal_features_batch(test_manifest, sample_every=10)
    print(f"\nFeature columns: {len([c for c in features.columns if c != 'run_id'])}")
    print(features.head())
