"""Enhanced feature extraction for pipeline_v3.

Adds ~60 new discriminative features on top of the base features from
industry_av_model, targeting the weak classes (01, 02, 07) that confuse
with each other due to overlapping thermal signatures.

New feature groups:
- Pool shape quality (~15): circularity, solidity, eccentricity, Hu moments
- Intensity distribution (~10): skewness, kurtosis, entropy, percentiles
- 5-segment temporal (~25): finer temporal resolution than 3-segment base
- Pool dynamics (~6): 2nd derivative, autocorrelation, higher-order stats
- Self-normalized ratios (~15): CV, ratios, densities, cross-modal
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from .config import AUDIO_SR, VIDEO_SAMPLE_EVERY


def _safe_float(x: float) -> float:
    if not np.isfinite(x):
        return 0.0
    return float(x)


def _as_float_array(x) -> np.ndarray:
    arr = np.asarray(list(x), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.array([0.0], dtype=float)
    return arr


# ──────────────────────────────────────────────────────────
# Pool shape features (per-frame, then aggregated)
# ──────────────────────────────────────────────────────────

def _compute_shape_features(gray: np.ndarray, hot_thresh: int = 200) -> dict:
    """Compute pool shape quality metrics for a single frame."""
    _, hot_mask = cv2.threshold(gray, hot_thresh, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(hot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pool = max(contours, key=cv2.contourArea) if contours else None

    feats = {
        "circularity": 0.0,
        "solidity": 0.0,
        "eccentricity": 0.0,
    }

    if pool is None or cv2.contourArea(pool) < 10:
        return feats

    area = cv2.contourArea(pool)
    perimeter = cv2.arcLength(pool, True)

    # Circularity: 4*pi*area / perimeter^2 (1.0 = perfect circle)
    if perimeter > 0:
        feats["circularity"] = _safe_float(4.0 * np.pi * area / (perimeter ** 2))

    # Solidity: area / convex_hull_area
    hull = cv2.convexHull(pool)
    hull_area = cv2.contourArea(hull)
    if hull_area > 0:
        feats["solidity"] = _safe_float(area / hull_area)

    # Eccentricity from fitted ellipse
    if len(pool) >= 5:
        try:
            _, axes, _ = cv2.fitEllipse(pool)
            a, b = max(axes), min(axes)
            if a > 0:
                feats["eccentricity"] = _safe_float(np.sqrt(1.0 - (b / a) ** 2))
        except cv2.error:
            pass

    return feats


def _compute_intensity_features(gray: np.ndarray, hot_thresh: int = 200) -> dict:
    """Compute intensity distribution features within the hot zone."""
    hot_pixels = gray[gray > hot_thresh].astype(float)

    feats = {
        "hot_skewness": 0.0,
        "hot_kurtosis": 0.0,
        "hot_entropy": 0.0,
        "hot_p10": 0.0,
        "hot_p90": 0.0,
        "hot_iqr": 0.0,
        "hot_bimodality": 0.0,
    }

    if len(hot_pixels) < 10:
        return feats

    feats["hot_skewness"] = _safe_float(float(sp_stats.skew(hot_pixels)))
    feats["hot_kurtosis"] = _safe_float(float(sp_stats.kurtosis(hot_pixels)))
    feats["hot_p10"] = _safe_float(float(np.percentile(hot_pixels, 10)))
    feats["hot_p90"] = _safe_float(float(np.percentile(hot_pixels, 90)))
    feats["hot_iqr"] = _safe_float(float(np.percentile(hot_pixels, 75) - np.percentile(hot_pixels, 25)))

    # Entropy of intensity histogram in hot zone
    hist, _ = np.histogram(hot_pixels, bins=32, density=True)
    hist = hist[hist > 0]
    if len(hist) > 0:
        feats["hot_entropy"] = _safe_float(float(-np.sum(hist * np.log2(hist + 1e-10))))

    # Bimodality coefficient: (skew^2 + 1) / (kurtosis + 3)
    skw = sp_stats.skew(hot_pixels)
    krt = sp_stats.kurtosis(hot_pixels)
    feats["hot_bimodality"] = _safe_float(float((skw ** 2 + 1) / (krt + 3 + 1e-8)))

    return feats


def _process_video_enhanced(avi_path: str, sample_every: int = VIDEO_SAMPLE_EVERY) -> list[dict]:
    """Process video extracting enhanced per-frame features.

    Returns list of dicts with shape + intensity features per sampled frame.
    """
    cap = cv2.VideoCapture(str(avi_path))
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 31
    all_features = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every == 0:
            gray = frame[:, :, 0] if len(frame.shape) == 3 else frame
            shape_feats = _compute_shape_features(gray)
            intensity_feats = _compute_intensity_features(gray)

            feats = {}
            feats.update(shape_feats)
            feats.update(intensity_feats)
            feats["frame_idx"] = frame_idx
            feats["timestamp"] = frame_idx / fps

            # Also extract pool_area and other base signals for temporal analysis
            _, hot_mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(hot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            pool = max(contours, key=cv2.contourArea) if contours else None

            feats["pool_area"] = float(cv2.contourArea(pool)) if pool is not None and cv2.contourArea(pool) > 10 else 0.0
            feats["hot_pixel_ratio"] = float(np.sum(gray > 200) / gray.size)
            feats["spatter_count"] = float(sum(1 for c in contours if 5 < cv2.contourArea(c) < (feats["pool_area"] * 0.1 + 1))) if contours else 0.0

            # Pool symmetry
            if pool is not None and cv2.contourArea(pool) > 10:
                M = cv2.moments(pool)
                cx = M["m10"] / M["m00"] if M["m00"] > 0 else gray.shape[1] / 2
                left = np.sum(gray[:, :int(cx)] > 200)
                right = np.sum(gray[:, int(cx):] > 200)
                feats["symmetry"] = float(min(left, right) / max(left, right)) if max(left, right) > 0 else 1.0
            else:
                feats["symmetry"] = 1.0

            # Thermal gradient
            sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            grad_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
            if pool is not None and cv2.contourArea(pool) > 10:
                edge_mask = np.zeros_like(gray)
                cv2.drawContours(edge_mask, [pool], -1, 255, thickness=5)
                edge_grad = grad_mag[edge_mask > 0]
                feats["gradient"] = float(edge_grad.mean()) if len(edge_grad) > 0 else 0.0
            else:
                feats["gradient"] = 0.0

            all_features.append(feats)

        frame_idx += 1

    cap.release()
    return all_features


# ──────────────────────────────────────────────────────────
# Temporal feature aggregation
# ──────────────────────────────────────────────────────────

def _split_n(arr: np.ndarray, n: int) -> list[np.ndarray]:
    """Split array into n segments, ensuring no empty segments."""
    arr = _as_float_array(arr)
    return [seg if len(seg) > 0 else np.array([0.0]) for seg in np.array_split(arr, n)]


def _five_segment_features(prefix: str, arr: np.ndarray) -> dict[str, float]:
    """Compute 5-segment temporal features + inter-segment deltas."""
    out: dict[str, float] = {}
    segments = _split_n(arr, 5)
    seg_means = []
    seg_stds = []

    for i, seg in enumerate(segments, start=1):
        m = float(np.mean(seg))
        s = float(np.std(seg))
        out[f"{prefix}_s5_{i}_mean"] = _safe_float(m)
        out[f"{prefix}_s5_{i}_std"] = _safe_float(s)
        seg_means.append(m)
        seg_stds.append(s)

    # Inter-segment deltas (4 deltas between 5 segments)
    for i in range(len(seg_means) - 1):
        out[f"{prefix}_s5_delta_{i+1}_{i+2}"] = _safe_float(seg_means[i + 1] - seg_means[i])

    # Overall trend: last segment mean - first segment mean
    out[f"{prefix}_s5_trend"] = _safe_float(seg_means[-1] - seg_means[0])

    return out


def _dynamics_features(prefix: str, arr: np.ndarray) -> dict[str, float]:
    """Compute pool dynamics: 2nd derivative, autocorrelation, higher-order stats."""
    arr = _as_float_array(arr)
    out: dict[str, float] = {}

    # 2nd derivative (acceleration)
    if arr.size >= 3:
        d2 = np.diff(arr, n=2)
        out[f"{prefix}_accel_mean"] = _safe_float(float(np.mean(np.abs(d2))))
        out[f"{prefix}_accel_max"] = _safe_float(float(np.max(np.abs(d2))))
    else:
        out[f"{prefix}_accel_mean"] = 0.0
        out[f"{prefix}_accel_max"] = 0.0

    # Autocorrelation at lag 5 and 10
    for lag in [5, 10]:
        if arr.size > lag + 1:
            c = np.corrcoef(arr[:-lag], arr[lag:])[0, 1]
            out[f"{prefix}_autocorr_{lag}"] = _safe_float(float(c))
        else:
            out[f"{prefix}_autocorr_{lag}"] = 0.0

    # Skewness and kurtosis of the time-series
    if arr.size > 3:
        out[f"{prefix}_ts_skew"] = _safe_float(float(sp_stats.skew(arr)))
        out[f"{prefix}_ts_kurt"] = _safe_float(float(sp_stats.kurtosis(arr)))
    else:
        out[f"{prefix}_ts_skew"] = 0.0
        out[f"{prefix}_ts_kurt"] = 0.0

    return out


# ──────────────────────────────────────────────────────────
# Main enhanced feature extraction
# ──────────────────────────────────────────────────────────

def extract_enhanced_features(avi_path: str | Path, sample_every: int = VIDEO_SAMPLE_EVERY) -> dict[str, float]:
    """Extract ~60 enhanced features from a single video.

    Returns dict with prefix "e_" for all enhanced features.
    """
    avi_path = str(avi_path)
    if not avi_path:
        return {}

    try:
        frame_features = _process_video_enhanced(avi_path, sample_every=sample_every)
    except Exception:
        return {}

    if not frame_features:
        return {}

    ff = pd.DataFrame(frame_features)
    if ff.empty:
        return {}

    active_mask = ff["pool_area"].astype(float).to_numpy() > 0
    out: dict[str, float] = {}

    # ── 1. Pool shape quality aggregation (~15 features) ──
    shape_cols = ["circularity", "solidity", "eccentricity"]
    for col in shape_cols:
        if col not in ff.columns:
            ff[col] = 0.0

        vals = ff.loc[active_mask, col].astype(float).to_numpy() if active_mask.sum() > 5 else ff[col].astype(float).to_numpy()
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            vals = np.array([0.0])

        out[f"e_{col}_mean"] = _safe_float(float(np.mean(vals)))
        out[f"e_{col}_std"] = _safe_float(float(np.std(vals)))
        cv = float(np.std(vals) / (np.mean(vals) + 1e-8))
        out[f"e_{col}_cv"] = _safe_float(cv)

    # Hu moments of the pool shape (7 moment invariants, mean across active frames)
    # We compute them from pool_area proxy: use circularity+solidity+eccentricity as a compact shape descriptor
    # Already captured above — Hu moments are too expensive per-frame, skip for speed

    # ── 2. Intensity distribution aggregation (~10 features) ──
    intensity_cols = ["hot_skewness", "hot_kurtosis", "hot_entropy", "hot_p10", "hot_p90", "hot_iqr", "hot_bimodality"]
    for col in intensity_cols:
        if col not in ff.columns:
            ff[col] = 0.0
        vals = ff.loc[active_mask, col].astype(float).to_numpy() if active_mask.sum() > 5 else ff[col].astype(float).to_numpy()
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            vals = np.array([0.0])
        out[f"e_{col}_mean"] = _safe_float(float(np.mean(vals)))

    # Extra: std of skewness and kurtosis (captures variability)
    for col in ["hot_skewness", "hot_kurtosis", "hot_entropy"]:
        vals = ff.loc[active_mask, col].astype(float).to_numpy() if active_mask.sum() > 5 else ff[col].astype(float).to_numpy()
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            vals = np.array([0.0])
        out[f"e_{col}_std"] = _safe_float(float(np.std(vals)))

    # ── 3. Five-segment temporal features (~25 features) ──
    temporal_signals = {
        "pool_area": ff["pool_area"].astype(float).to_numpy(),
        "hot_pixel_ratio": ff["hot_pixel_ratio"].astype(float).to_numpy(),
        "spatter_count": ff["spatter_count"].astype(float).to_numpy(),
        "symmetry": ff["symmetry"].astype(float).to_numpy(),
        "gradient": ff["gradient"].astype(float).to_numpy(),
    }

    for sig_name, sig_arr in temporal_signals.items():
        out.update(_five_segment_features(f"e_{sig_name}", sig_arr))

    # ── 4. Pool dynamics (~6 features) ──
    pool_area_arr = ff["pool_area"].astype(float).to_numpy()
    out.update(_dynamics_features("e_pool_area", pool_area_arr))

    # ── 5. Self-normalized ratios ──
    # Pool area coefficient of variation (already in base, but recomputed on active frames)
    active_areas = pool_area_arr[active_mask] if active_mask.sum() > 5 else pool_area_arr
    active_areas = active_areas[np.isfinite(active_areas)]
    if active_areas.size == 0:
        active_areas = np.array([0.0])

    out["e_pool_area_cv"] = _safe_float(float(np.std(active_areas) / (np.mean(active_areas) + 1e-8)))

    # Hot/warm ratio from frame-level data
    hot_mean = float(np.mean(ff["hot_pixel_ratio"].astype(float).to_numpy()))
    # Warm pixel ratio not directly available in enhanced extraction, use proxy
    out["e_hot_pixel_density"] = _safe_float(hot_mean)

    # Spatter density: mean spatter count normalized by pool area
    mean_spatter = float(np.mean(ff["spatter_count"].astype(float).to_numpy()))
    mean_area = float(np.mean(pool_area_arr))
    out["e_spatter_density"] = _safe_float(mean_spatter / (mean_area + 1e-8))

    # Anomaly frame density
    active_count = float(active_mask.sum())
    total_count = float(len(ff))
    out["e_active_ratio"] = _safe_float(active_count / (total_count + 1e-8))

    # Symmetry variability
    sym_arr = ff["symmetry"].astype(float).to_numpy()
    active_sym = sym_arr[active_mask] if active_mask.sum() > 5 else sym_arr
    active_sym = active_sym[np.isfinite(active_sym)]
    if active_sym.size == 0:
        active_sym = np.array([1.0])
    out["e_symmetry_cv"] = _safe_float(float(np.std(active_sym) / (np.mean(active_sym) + 1e-8)))
    out["e_symmetry_min"] = _safe_float(float(np.min(active_sym)))

    # Gradient stability
    grad_arr = ff["gradient"].astype(float).to_numpy()
    active_grad = grad_arr[active_mask] if active_mask.sum() > 5 else grad_arr
    active_grad = active_grad[np.isfinite(active_grad)]
    if active_grad.size == 0:
        active_grad = np.array([0.0])
    out["e_gradient_cv"] = _safe_float(float(np.std(active_grad) / (np.mean(active_grad) + 1e-8)))

    # Circularity-solidity interaction
    circ_mean = out.get("e_circularity_mean", 0.0)
    solid_mean = out.get("e_solidity_mean", 0.0)
    out["e_shape_quality"] = _safe_float(circ_mean * solid_mean)

    # Pool area range ratio (max-min)/mean — indicates instability
    if active_areas.size > 1:
        out["e_pool_area_range_ratio"] = _safe_float(
            float((np.max(active_areas) - np.min(active_areas)) / (np.mean(active_areas) + 1e-8))
        )
    else:
        out["e_pool_area_range_ratio"] = 0.0

    # Force all values finite
    for k, v in list(out.items()):
        if not np.isfinite(v):
            out[k] = 0.0

    return out


def compute_cross_feature_ratios(base_feats: dict[str, float], enhanced_feats: dict[str, float]) -> dict[str, float]:
    """Compute cross-modal and cross-feature ratios between base and enhanced features.

    These self-normalized features help discriminate the weak classes.
    """
    out: dict[str, float] = {}

    # Video-audio cross-modal ratios
    v_hot = base_feats.get("v_hot_pixel_ratio_mean", 0.0)
    v_area = base_feats.get("v_pool_area_mean", 0.0)
    v_spatter = base_feats.get("v_spatter_count_mean", 0.0)
    v_gradient = base_feats.get("v_thermal_gradient_mean", 0.0)
    v_symmetry = base_feats.get("v_pool_symmetry_mean", 0.0)

    a_rms = base_feats.get("a_rms_mean", 0.0)
    a_centroid = base_feats.get("a_centroid_mean", 0.0)
    a_flatness = base_feats.get("a_flatness_mean", 0.0)
    a_bandwidth = base_feats.get("a_bandwidth_mean", 0.0)
    a_zcr = base_feats.get("a_zcr_mean", 0.0)
    a_onset = base_feats.get("a_onset_rate", 0.0)

    # Area-audio ratios (helps distinguish 01 vs 02 vs 07)
    out["r_area_over_rms"] = _safe_float(v_area / (a_rms + 1e-8))
    out["r_area_over_centroid"] = _safe_float(v_area / (a_centroid + 1e-8))
    out["r_area_times_flatness"] = _safe_float(v_area * a_flatness)

    # Spatter-audio ratios
    out["r_spatter_over_zcr"] = _safe_float(v_spatter / (a_zcr + 1e-8))
    out["r_spatter_times_onset"] = _safe_float(v_spatter * a_onset)

    # Gradient-audio ratios
    out["r_gradient_times_rms"] = _safe_float(v_gradient * a_rms)

    # Symmetry-audio ratios
    out["r_symmetry_times_bandwidth"] = _safe_float(v_symmetry * a_bandwidth)

    # Shape quality ratios (from enhanced features)
    e_circ = enhanced_feats.get("e_circularity_mean", 0.0)
    e_solid = enhanced_feats.get("e_solidity_mean", 0.0)
    e_entropy = enhanced_feats.get("e_hot_entropy_mean", 0.0)

    out["r_circ_over_area_cv"] = _safe_float(e_circ / (enhanced_feats.get("e_pool_area_cv", 0.0) + 1e-8))
    out["r_solidity_over_spatter"] = _safe_float(e_solid / (v_spatter + 1e-8))
    out["r_entropy_times_gradient"] = _safe_float(e_entropy * v_gradient)
    out["r_hot_over_symmetry"] = _safe_float(v_hot / (v_symmetry + 1e-8))

    # Temporal stability ratios
    v_area_std = base_feats.get("v_pool_area_std", 0.0)
    v_area_mean = base_feats.get("v_pool_area_mean", 0.0)
    out["r_area_stability"] = _safe_float(v_area_mean / (v_area_std + 1e-8))

    v_hot_std = base_feats.get("v_hot_pixel_ratio_std", 0.0)
    out["r_hot_stability"] = _safe_float(v_hot / (v_hot_std + 1e-8))

    # Force finite
    for k, v in list(out.items()):
        if not np.isfinite(v):
            out[k] = 0.0

    return out


def extract_enhanced_feature_table(
    manifest: pd.DataFrame,
    id_col: str,
    avi_col: str,
    sample_every: int = VIDEO_SAMPLE_EVERY,
    cache_path: Optional[Path] = None,
    force: bool = False,
    log_every: int = 25,
) -> pd.DataFrame:
    """Extract enhanced features for all samples in manifest.

    Returns DataFrame with id_col + enhanced feature columns.
    """
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists() and not force:
            cached = pd.read_pickle(cache_path)
            if id_col in cached.columns:
                print(f"  Loaded enhanced features from cache: {cache_path}")
                return cached

    rows: list[dict] = []
    n = len(manifest)
    for i, row in manifest.iterrows():
        row_id = row[id_col]
        if i == 0 or (i + 1) % log_every == 0 or i + 1 == n:
            print(f"  [enh {i+1:04d}/{n:04d}] extracting {row_id}")

        avi = row.get(avi_col, "")
        feats = extract_enhanced_features(avi, sample_every=sample_every)
        feats[id_col] = row_id
        rows.append(feats)

    df = pd.DataFrame(rows).fillna(0.0)
    feature_cols = sorted([c for c in df.columns if c != id_col])
    df = df[[id_col] + feature_cols]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache_path)
        print(f"  Saved enhanced features to: {cache_path}")

    return df
