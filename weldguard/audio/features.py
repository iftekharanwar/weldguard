"""Audio feature extraction from welding FLAC files.

Uses librosa for spectral features. PANNs embeddings are optional (audio/embeddings.py).
"""
import numpy as np
import pandas as pd
from pathlib import Path

from weldguard.config import AUDIO_SR_ORIGINAL, FEATURES_DIR

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False
    print("WARNING: librosa not installed. Audio features will be zeros.")


def extract_audio_features(flac_path: str) -> dict:
    """Extract spectral and temporal audio features from a FLAC file."""
    if not HAS_LIBROSA:
        return {}

    try:
        y, sr = librosa.load(flac_path, sr=AUDIO_SR_ORIGINAL, mono=True)
    except Exception as e:
        print(f"  ERROR loading {flac_path}: {e}")
        return {}

    features = {}

    # MFCC (13 coefficients, aggregated over time)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    for i in range(13):
        features[f"a_mfcc{i}_mean"] = float(np.mean(mfcc[i]))
        features[f"a_mfcc{i}_std"] = float(np.std(mfcc[i]))

    # Spectral features
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    features["a_spectral_centroid_mean"] = float(np.mean(spectral_centroid))
    features["a_spectral_centroid_std"] = float(np.std(spectral_centroid))

    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    features["a_spectral_rolloff_mean"] = float(np.mean(spectral_rolloff))
    features["a_spectral_rolloff_std"] = float(np.std(spectral_rolloff))

    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    features["a_spectral_bandwidth_mean"] = float(np.mean(spectral_bandwidth))
    features["a_spectral_bandwidth_std"] = float(np.std(spectral_bandwidth))

    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    features["a_zcr_mean"] = float(np.mean(zcr))
    features["a_zcr_std"] = float(np.std(zcr))

    # RMS energy
    rms = librosa.feature.rms(y=y)[0]
    features["a_rms_mean"] = float(np.mean(rms))
    features["a_rms_std"] = float(np.std(rms))
    features["a_rms_max"] = float(np.max(rms))

    # Mel spectrogram energy in bands
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # Low / mid / high frequency band energy
    features["a_mel_low_mean"] = float(np.mean(mel_db[:16, :]))
    features["a_mel_mid_mean"] = float(np.mean(mel_db[16:48, :]))
    features["a_mel_high_mean"] = float(np.mean(mel_db[48:, :]))

    # Temporal dynamics: energy envelope changes
    if len(rms) > 1:
        rms_diff = np.diff(rms)
        features["a_rms_diff_mean"] = float(np.mean(rms_diff))
        features["a_rms_diff_std"] = float(np.std(rms_diff))
        features["a_rms_diff_max"] = float(np.max(np.abs(rms_diff)))
    else:
        features["a_rms_diff_mean"] = 0.0
        features["a_rms_diff_std"] = 0.0
        features["a_rms_diff_max"] = 0.0

    return features


def extract_audio_features_batch(manifest: pd.DataFrame) -> pd.DataFrame:
    """Extract audio features for all runs in manifest."""
    all_rows = []
    total = len(manifest)

    for i, row in manifest.iterrows():
        run_id = row["run_id"]
        flac_path = row["flac_path"]

        if (i + 1) % 100 == 0 or i == 0:
            print(f"  Audio [{i+1}/{total}] {run_id}")

        feats = extract_audio_features(flac_path)
        feats["run_id"] = run_id
        all_rows.append(feats)

    df = pd.DataFrame(all_rows).fillna(0)

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FEATURES_DIR / "audio_features.pkl"
    df.to_pickle(out_path)
    print(f"Saved audio features ({df.shape}) to {out_path}")

    return df


if __name__ == "__main__":
    from weldguard.config import ARTIFACTS_DIR
    manifest = pd.read_csv(ARTIFACTS_DIR / "manifest.csv")
    test_manifest = manifest.head(3)
    features = extract_audio_features_batch(test_manifest)
    print(f"\nFeature columns: {len([c for c in features.columns if c != 'run_id'])}")
