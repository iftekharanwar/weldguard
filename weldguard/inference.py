"""One-command inference: python -m weldguard.inference --test_dir PATH

Generates submission.csv with sample_id, pred_label_code, p_defect
"""
import argparse
import pandas as pd
import numpy as np
import pickle
import os
from pathlib import Path

from weldguard.config import (
    MODELS_DIR, DEFECT_LABELS, SUBMISSION_MAP, VALID_SUBMISSION_CODES,
    THERMAL_SAMPLE_EVERY,
)
from weldguard.thermal.processor import process_video
from weldguard.thermal.features import summarize_thermal_features
from weldguard.audio.features import extract_audio_features
from weldguard.sensor.features import extract_sensor_features


def load_models():
    """Load trained models. Prefers ensemble if available."""
    label_maps = pickle.load(open(MODELS_DIR / "label_maps.pkl", "rb"))

    # Try ensemble first
    ensemble = None
    ensemble_path = MODELS_DIR / "ensemble.pkl"
    if ensemble_path.exists():
        try:
            ensemble = pickle.load(open(ensemble_path, "rb"))
            print(f"  Ensemble loaded: {len(ensemble['models'])} models")
        except Exception as e:
            print(f"  Ensemble load failed: {e}")

    # Also load primary/boosted for fallback
    primary = None
    try:
        pbin = pickle.load(open(MODELS_DIR / "primary_binary_clf.pkl", "rb"))
        pmulti = pickle.load(open(MODELS_DIR / "primary_multi_clf.pkl", "rb"))
        pcols = pickle.load(open(MODELS_DIR / "primary_feature_cols.pkl", "rb"))
        pthresh = pickle.load(open(MODELS_DIR / "primary_threshold.pkl", "rb"))
        primary = (pbin, pmulti, pcols, pthresh)
    except Exception:
        pass

    boosted = None
    try:
        bbin = pickle.load(open(MODELS_DIR / "boosted_binary_clf.pkl", "rb"))
        bmulti = pickle.load(open(MODELS_DIR / "boosted_multi_clf.pkl", "rb"))
        bcols = pickle.load(open(MODELS_DIR / "boosted_feature_cols.pkl", "rb"))
        bthresh = pickle.load(open(MODELS_DIR / "boosted_threshold.pkl", "rb"))
        boosted = (bbin, bmulti, bcols, bthresh)
    except Exception:
        pass

    if primary is None and boosted is None and ensemble is None:
        # Fallback to old single-model
        obin = pickle.load(open(MODELS_DIR / "binary_clf.pkl", "rb"))
        omulti = pickle.load(open(MODELS_DIR / "multi_clf.pkl", "rb"))
        ocols = pickle.load(open(MODELS_DIR / "feature_cols.pkl", "rb"))
        othresh = pickle.load(open(MODELS_DIR / "best_threshold.pkl", "rb"))
        primary = (obin, omulti, ocols, othresh)
        boosted = primary

    return primary, boosted, label_maps, ensemble


def run_inference_ensemble(all_feats, ensemble):
    """Run inference using the 3-model ensemble. Returns (pred_code, p_defect)."""
    feat_cols = ensemble['feat_cols']
    selected_idx = ensemble['selected_idx']
    qt_sel = ensemble['qt_sel']
    qt_all = ensemble['qt_all']
    threshold = ensemble['threshold']
    int_to_label = ensemble['int_to_label']

    # Build full feature vector
    X_full = np.array([[all_feats.get(c, 0.0) for c in feat_cols]])
    X_sel = X_full[:, selected_idx]

    p_list = []
    multi_proba_list = []

    for m in ensemble['models']:
        if m['type'] == 'selected':
            X_in = X_sel
        elif m['type'] == 'selected_qt':
            X_in = np.hstack([X_sel, qt_sel.transform(X_sel)])
        elif m['type'] == 'all_qt':
            X_in = np.hstack([X_full, qt_all.transform(X_full)])
        else:
            X_in = X_sel

        p = float(m['binary'].predict_proba(X_in)[0, 1])
        mp = m['multi'].predict_proba(X_in)[0]
        p_list.append(p)
        multi_proba_list.append(mp)

    # Average probabilities
    p_defect = np.mean(p_list)
    multi_proba = np.mean(multi_proba_list, axis=0)

    is_defect = p_defect >= threshold

    if not is_defect:
        return "00", p_defect

    # Pick best non-00 class
    pred_enc = np.argmax(multi_proba)
    pred_code = str(int(int_to_label[int(pred_enc)])).zfill(2)

    if pred_code != "00":
        return pred_code, p_defect

    # Conflict: binary=defect, multi=00 → pick next best
    for enc_idx in np.argsort(multi_proba)[::-1]:
        code = str(int(int_to_label[int(enc_idx)])).zfill(2)
        if code != "00":
            return code, p_defect

    return "01", p_defect  # safe fallback


def run_inference(all_feats, model_tuple, label_maps):
    """Run inference on a single sample. Returns (pred_code, p_defect)."""
    binary_clf, multi_clf, feature_cols, threshold = model_tuple

    X = np.array([[all_feats.get(c, 0.0) for c in feature_cols]])
    p_defect = float(binary_clf.predict_proba(X)[0, 1])
    pred_enc = int(multi_clf.predict(X)[0])
    pred_code = str(int(label_maps["int_to_label"][pred_enc])).zfill(2)
    is_defect = p_defect >= threshold

    if not is_defect:
        final_code = "00"
    elif pred_code != "00":
        final_code = pred_code
    else:
        # Conflict: binary=defect, multiclass=00 → pick next best non-00
        proba = multi_clf.predict_proba(X)[0]
        class_order = np.argsort(proba)[::-1]
        final_code = "01"  # safe fallback
        for enc_idx in class_order:
            code = str(int(label_maps["int_to_label"][int(enc_idx)])).zfill(2)
            if code != "00":
                final_code = code
                break

    return final_code, p_defect


def map_to_submission_code(pred_code):
    """Map internal 7-class code to valid submission code using SUBMISSION_MAP."""
    mapped = SUBMISSION_MAP.get(pred_code, pred_code)
    if mapped not in VALID_SUBMISSION_CODES:
        print(f"WARNING: code {pred_code} -> {mapped} not in valid submission codes")
    return mapped


def process_sample(sample_dir, primary, boosted, label_maps, ensemble=None):
    """Process a single test sample directory."""
    sample_dir = Path(sample_dir)
    sample_id = sample_dir.name

    thermal_feats = {}
    audio_feats = {}
    sensor_feats = {}

    # Find files
    avi_files = list(sample_dir.glob("*.avi")) + list(sample_dir.glob("*.mp4"))
    flac_files = list(sample_dir.glob("*.flac")) + list(sample_dir.glob("*.wav"))
    csv_files = list(sample_dir.glob("*.csv"))

    # Extract thermal features
    if avi_files:
        frame_feats = process_video(str(avi_files[0]), sample_every=THERMAL_SAMPLE_EVERY)
        thermal_feats = summarize_thermal_features(frame_feats)

    # Extract audio features
    if flac_files:
        audio_feats = extract_audio_features(str(flac_files[0]))

    # Extract sensor features
    if csv_files:
        sensor_feats = extract_sensor_features(str(csv_files[0]))

    # Combine all features
    all_feats = {}
    if thermal_feats:
        all_feats.update(thermal_feats)
    if audio_feats:
        all_feats.update(audio_feats)
    if sensor_feats:
        all_feats.update(sensor_feats)

    # Use ensemble if available (preferred)
    if ensemble is not None:
        pred_code, p_defect = run_inference_ensemble(all_feats, ensemble)
    else:
        # Fallback: select model based on sensor availability
        has_sensor = sensor_feats and any(v != 0 for v in sensor_feats.values())
        model = boosted if (has_sensor and boosted) else primary
        pred_code, p_defect = run_inference(all_feats, model, label_maps)

    # Map to submission code
    submission_code = map_to_submission_code(pred_code)

    return sample_id, submission_code, p_defect


def main():
    parser = argparse.ArgumentParser(description="WeldGuard Inference")
    parser.add_argument("--test_dir", required=True, help="Path to test data directory")
    parser.add_argument("--output", default="submission.csv", help="Output CSV path")
    args = parser.parse_args()

    test_dir = Path(args.test_dir)
    if not test_dir.exists():
        print(f"ERROR: {test_dir} does not exist")
        return

    print("Loading models...")
    primary, boosted, label_maps, ensemble = load_models()
    print(f"Primary model: {'loaded' if primary else 'MISSING'}")
    print(f"Boosted model: {'loaded' if boosted else 'MISSING'}")
    print(f"Ensemble: {'loaded' if ensemble else 'not available'}")

    # Find all sample directories
    sample_dirs = sorted([d for d in test_dir.iterdir() if d.is_dir()])
    print(f"Found {len(sample_dirs)} samples")

    results = []
    for i, sample_dir in enumerate(sample_dirs):
        print(f"[{i+1}/{len(sample_dirs)}] Processing {sample_dir.name}...")
        sample_id, pred_code, p_defect = process_sample(
            sample_dir, primary, boosted, label_maps, ensemble
        )
        results.append({
            "sample_id": sample_id,
            "pred_label_code": pred_code,
            "p_defect": round(p_defect, 6),
        })

    # Create submission
    submission = pd.DataFrame(results)
    submission["pred_label_code"] = submission["pred_label_code"].astype(str).str.zfill(2)
    submission.to_csv(args.output, index=False)
    print(f"\nSubmission saved to {args.output}")
    print(f"Rows: {len(submission)}")
    print(f"Code distribution:\n{submission.pred_label_code.value_counts().to_string()}")

    # Validate
    invalid = submission[~submission.pred_label_code.isin(VALID_SUBMISSION_CODES)]
    if len(invalid) > 0:
        print(f"\nWARNING: {len(invalid)} rows have invalid submission codes!")
        print(invalid)
    else:
        print("\nAll submission codes are valid.")


if __name__ == "__main__":
    main()
