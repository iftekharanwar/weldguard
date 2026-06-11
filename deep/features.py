from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import AUDIO_SR, VIDEO_SAMPLE_EVERY

try:
    import librosa
except Exception:  # pragma: no cover
    librosa = None

from weldguard.thermal.processor import detect_anomaly_frames, process_video


def _as_float_array(x: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(x), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.array([0.0], dtype=float)
    return arr


def _summary(prefix: str, arr: np.ndarray) -> dict[str, float]:
    arr = _as_float_array(arr)
    q10 = float(np.quantile(arr, 0.10))
    q90 = float(np.quantile(arr, 0.90))
    med = float(np.median(arr))
    out = {
        f"{prefix}_mean": float(arr.mean()),
        f"{prefix}_std": float(arr.std()),
        f"{prefix}_min": float(arr.min()),
        f"{prefix}_max": float(arr.max()),
        f"{prefix}_median": med,
        f"{prefix}_q10": q10,
        f"{prefix}_q90": q90,
        f"{prefix}_iqr": float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25)),
    }
    out[f"{prefix}_range"] = out[f"{prefix}_max"] - out[f"{prefix}_min"]
    return out


def _split_three(arr: np.ndarray) -> list[np.ndarray]:
    arr = _as_float_array(arr)
    return [seg if len(seg) > 0 else np.array([0.0]) for seg in np.array_split(arr, 3)]


def _slope(arr: np.ndarray) -> float:
    arr = _as_float_array(arr)
    if arr.size < 2:
        return 0.0
    x = np.arange(arr.size, dtype=float)
    xc = x - x.mean()
    yc = arr - arr.mean()
    denom = float(np.sum(xc * xc))
    if denom == 0:
        return 0.0
    return float(np.sum(xc * yc) / denom)


def _diff_stats(prefix: str, arr: np.ndarray) -> dict[str, float]:
    arr = _as_float_array(arr)
    if arr.size < 2:
        diffs = np.array([0.0], dtype=float)
    else:
        diffs = np.diff(arr)
    return {
        f"{prefix}_diff_mean": float(diffs.mean()),
        f"{prefix}_diff_std": float(diffs.std()),
        f"{prefix}_diff_max_abs": float(np.max(np.abs(diffs))),
        f"{prefix}_diff_pos_ratio": float(np.mean(diffs > 0)),
    }


def extract_video_features(avi_path: str | Path, sample_every: int = VIDEO_SAMPLE_EVERY) -> dict[str, float]:
    avi_path = str(avi_path)
    if not avi_path:
        return {}

    try:
        frame_features = process_video(avi_path, sample_every=sample_every)
    except Exception:
        return {}

    if not frame_features:
        return {}

    ff = pd.DataFrame(frame_features)
    if ff.empty:
        return {}

    # Keep only finite numeric columns we care about
    signal_cols = [
        "hot_pixel_ratio",
        "warm_pixel_ratio",
        "pool_area",
        "pool_aspect_ratio",
        "pool_symmetry",
        "thermal_gradient",
        "spatter_count",
        "mean_intensity",
        "max_intensity",
        "pool_bbox_width",
        "pool_bbox_height",
    ]
    for col in signal_cols:
        if col not in ff.columns:
            ff[col] = 0.0

    active_mask = ff["pool_area"].astype(float).to_numpy() > 0
    out: dict[str, float] = {}

    robust_cols = {
        "hot_pixel_ratio",
        "warm_pixel_ratio",
        "pool_area",
        "pool_aspect_ratio",
        "pool_symmetry",
        "thermal_gradient",
        "spatter_count",
    }

    for col in signal_cols:
        series = ff[col].astype(float).to_numpy()
        active_series = series[active_mask] if active_mask.sum() > 10 else series
        target = active_series if col in robust_cols else series

        out.update(_summary(f"v_{col}", target))
        out[f"v_{col}_slope"] = _slope(target)
        out[f"v_{col}_early_late_delta"] = float(target[-1] - target[0]) if target.size > 1 else 0.0
        out.update(_diff_stats(f"v_{col}", target))

        segments = _split_three(target)
        for seg_idx, seg in enumerate(segments, start=1):
            out[f"v_{col}_seg{seg_idx}_mean"] = float(np.mean(seg))
            out[f"v_{col}_seg{seg_idx}_std"] = float(np.std(seg))

    # Cross-modal-friendly thermal stability descriptors
    if active_mask.sum() > 0:
        active_area = ff.loc[active_mask, "pool_area"].astype(float).to_numpy()
        out["v_active_ratio"] = float(np.mean(active_mask))
        out["v_pool_area_cv"] = float(np.std(active_area) / (np.mean(active_area) + 1e-8))
    else:
        out["v_active_ratio"] = 0.0
        out["v_pool_area_cv"] = 0.0

    anomalies = detect_anomaly_frames(frame_features)
    out["v_anomaly_count"] = float(len(anomalies))
    out["v_anomaly_spike_count"] = float(sum("pool_area_spike" in a.get("reasons", []) for a in anomalies))
    out["v_anomaly_drop_count"] = float(sum("pool_area_drop" in a.get("reasons", []) for a in anomalies))
    out["v_anomaly_spatter_count"] = float(sum("high_spatter" in a.get("reasons", []) for a in anomalies))
    out["v_anomaly_asym_count"] = float(sum("asymmetric_pool" in a.get("reasons", []) for a in anomalies))

    return out


def _segment_features(prefix: str, arr: np.ndarray) -> dict[str, float]:
    arr = _as_float_array(arr)
    out: dict[str, float] = {}
    for seg_idx, seg in enumerate(_split_three(arr), start=1):
        out[f"{prefix}_seg{seg_idx}_mean"] = float(np.mean(seg))
        out[f"{prefix}_seg{seg_idx}_std"] = float(np.std(seg))
    return out


def extract_audio_features(audio_path: str | Path, sr: int = AUDIO_SR) -> dict[str, float]:
    if librosa is None:
        return {}

    audio_path = str(audio_path)
    if not audio_path:
        return {}

    try:
        y, sr = librosa.load(audio_path, sr=sr, mono=True)
    except Exception:
        return {}

    if y.size == 0:
        return {}

    # Light denoising and amplitude normalization.
    y, _ = librosa.effects.trim(y, top_db=30)
    if y.size == 0:
        return {}
    y = y / (np.max(np.abs(y)) + 1e-8)

    out: dict[str, float] = {}

    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(y=y)[0]

    for name, arr in {
        "a_rms": rms,
        "a_zcr": zcr,
        "a_centroid": centroid,
        "a_bandwidth": bandwidth,
        "a_rolloff": rolloff,
        "a_flatness": flatness,
    }.items():
        out.update(_summary(name, arr))
        out.update(_segment_features(name, arr))
        out.update(_diff_stats(name, arr))

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    for i in range(mfcc.shape[0]):
        coeff = mfcc[i]
        out.update(_summary(f"a_mfcc{i}", coeff))

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    for i in range(contrast.shape[0]):
        band = contrast[i]
        out[f"a_contrast{i}_mean"] = float(np.mean(band))
        out[f"a_contrast{i}_std"] = float(np.std(band))

    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=12)
    for i in range(chroma.shape[0]):
        band = chroma[i]
        out[f"a_chroma{i}_mean"] = float(np.mean(band))
        out[f"a_chroma{i}_std"] = float(np.std(band))

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    out["a_onset_env_mean"] = float(np.mean(onset_env))
    out["a_onset_env_std"] = float(np.std(onset_env))
    out["a_onset_rate"] = float(len(librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr))) / (
        max(float(len(y)) / float(sr), 1e-8)
    )

    tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
    out["a_tempo"] = float(tempo[0]) if tempo.size else 0.0

    harmonic, percussive = librosa.effects.hpss(y)
    h_energy = float(np.mean(harmonic ** 2))
    p_energy = float(np.mean(percussive ** 2))
    out["a_harmonic_energy"] = h_energy
    out["a_percussive_energy"] = p_energy
    out["a_hp_ratio"] = h_energy / (p_energy + 1e-8)

    return out


def extract_multimodal_features(
    avi_path: str | Path,
    flac_path: str | Path,
    sample_every: int = VIDEO_SAMPLE_EVERY,
) -> dict[str, float]:
    out: dict[str, float] = {}
    out.update(extract_video_features(avi_path, sample_every=sample_every))
    out.update(extract_audio_features(flac_path))

    # A few robust cross-modal interactions.
    v_hot = out.get("v_hot_pixel_ratio_mean", 0.0)
    v_spatter = out.get("v_spatter_count_mean", 0.0)
    a_rms = out.get("a_rms_mean", 0.0)
    a_flat = out.get("a_flatness_mean", 0.0)

    out["x_hot_over_rms"] = v_hot / (a_rms + 1e-8)
    out["x_spatter_times_flatness"] = v_spatter * a_flat
    out["x_hot_times_onset"] = v_hot * out.get("a_onset_rate", 0.0)
    out["x_gradient_over_bandwidth"] = out.get("v_thermal_gradient_mean", 0.0) / (
        out.get("a_bandwidth_mean", 0.0) + 1e-8
    )

    # Force finite values for model safety.
    for k, v in list(out.items()):
        if not np.isfinite(v):
            out[k] = 0.0

    return out


def extract_feature_table(
    manifest: pd.DataFrame,
    id_col: str,
    avi_col: str,
    flac_col: str,
    sample_every: int = VIDEO_SAMPLE_EVERY,
    cache_path: Path | None = None,
    force: bool = False,
    log_every: int = 25,
) -> pd.DataFrame:
    cache_path = Path(cache_path) if cache_path is not None else None
    if cache_path is not None and cache_path.exists() and not force:
        cached = pd.read_pickle(cache_path)
        if id_col in cached.columns:
            return cached

    rows: list[dict] = []
    n = len(manifest)
    for i, row in manifest.iterrows():
        row_id = row[id_col]
        if i == 0 or (i + 1) % log_every == 0 or i + 1 == n:
            print(f"  [{i+1:04d}/{n:04d}] extracting {row_id}")

        feats = extract_multimodal_features(
            avi_path=row.get(avi_col, ""),
            flac_path=row.get(flac_col, ""),
            sample_every=sample_every,
        )
        feats[id_col] = row_id
        rows.append(feats)

    df = pd.DataFrame(rows).fillna(0.0)
    feature_cols = sorted([c for c in df.columns if c != id_col])
    df = df[[id_col] + feature_cols]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache_path)

    return df
