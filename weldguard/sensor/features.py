"""Sensor CSV feature extraction using statistical aggregation."""
import pandas as pd
import numpy as np
from pathlib import Path

from weldguard.config import SENSOR_NUMERIC_COLS, FEATURES_DIR


def load_sensor_csv(csv_path: str) -> pd.DataFrame:
    """Load and clean sensor CSV. Handles both 10-col (train) and 9-col (test) formats."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # Keep only numeric sensor columns that exist
    available = [c for c in SENSOR_NUMERIC_COLS if c in df.columns]
    return df[available].apply(pd.to_numeric, errors="coerce").fillna(0)


def extract_sensor_features(csv_path: str) -> dict:
    """Extract statistical features from sensor time-series."""
    df = load_sensor_csv(csv_path)
    features = {}

    for col in df.columns:
        values = df[col].values.astype(float)

        # Basic stats
        features[f"s_{col}_mean"] = float(np.mean(values))
        features[f"s_{col}_std"] = float(np.std(values))
        features[f"s_{col}_max"] = float(np.max(values))
        features[f"s_{col}_min"] = float(np.min(values))
        features[f"s_{col}_median"] = float(np.median(values))
        features[f"s_{col}_range"] = float(np.ptp(values))

        # Skew and kurtosis
        if np.std(values) > 0:
            features[f"s_{col}_skew"] = float(pd.Series(values).skew())
            features[f"s_{col}_kurtosis"] = float(pd.Series(values).kurtosis())
        else:
            features[f"s_{col}_skew"] = 0.0
            features[f"s_{col}_kurtosis"] = 0.0

        # Rate of change
        if len(values) > 1:
            diff = np.diff(values)
            features[f"s_{col}_diff_mean"] = float(np.mean(diff))
            features[f"s_{col}_diff_std"] = float(np.std(diff))
            features[f"s_{col}_diff_max"] = float(np.max(np.abs(diff)))
        else:
            features[f"s_{col}_diff_mean"] = 0.0
            features[f"s_{col}_diff_std"] = 0.0
            features[f"s_{col}_diff_max"] = 0.0

        # Active welding detection (Current > 10A = welding active)
        if col == "Primary Weld Current":
            active_mask = values > 10
            features["s_active_ratio"] = float(active_mask.sum() / len(values)) if len(values) > 0 else 0.0
            active_values = values[active_mask]
            if len(active_values) > 0:
                features["s_active_current_mean"] = float(np.mean(active_values))
                features["s_active_current_std"] = float(np.std(active_values))
            else:
                features["s_active_current_mean"] = 0.0
                features["s_active_current_std"] = 0.0

    # Cross-channel features
    if "Primary Weld Current" in df.columns and "Secondary Weld Voltage" in df.columns:
        current = df["Primary Weld Current"].values
        voltage = df["Secondary Weld Voltage"].values
        # Power proxy (current × voltage)
        power = current * voltage
        features["s_power_mean"] = float(np.mean(power))
        features["s_power_max"] = float(np.max(power))
        features["s_power_std"] = float(np.std(power))

    return features


def extract_sensor_features_batch(manifest: pd.DataFrame) -> pd.DataFrame:
    """Extract sensor features for all runs in manifest."""
    all_rows = []
    total = len(manifest)

    for i, row in manifest.iterrows():
        run_id = row["run_id"]
        csv_path = row["csv_path"]

        if (i + 1) % 100 == 0 or i == 0:
            print(f"  Sensor [{i+1}/{total}] {run_id}")

        try:
            feats = extract_sensor_features(csv_path)
        except Exception as e:
            print(f"  ERROR on {run_id}: {e}")
            feats = {}

        feats["run_id"] = run_id
        all_rows.append(feats)

    df = pd.DataFrame(all_rows).fillna(0)

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FEATURES_DIR / "sensor_features.pkl"
    df.to_pickle(out_path)
    print(f"Saved sensor features ({df.shape}) to {out_path}")

    return df


if __name__ == "__main__":
    from weldguard.config import ARTIFACTS_DIR
    manifest = pd.read_csv(ARTIFACTS_DIR / "manifest.csv")
    test_manifest = manifest.head(5)
    features = extract_sensor_features_batch(test_manifest)
    print(f"\nFeature columns: {len([c for c in features.columns if c != 'run_id'])}")
    print(features.columns.tolist()[:20])
