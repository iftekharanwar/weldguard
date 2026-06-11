"""One-command training pipeline: python -m weldguard.train

Steps:
1. Build manifest (if not exists)
2. Create train/val split (if not exists)
3. Extract features from all 3 modalities
4. Train primary (thermal+audio) and boosted (all 3) models
5. Calibrate probabilities
6. Evaluate and print metrics
"""
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, classification_report, confusion_matrix,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from weldguard.config import (
    SEED, ARTIFACTS_DIR, SPLITS_DIR, FEATURES_DIR, MODELS_DIR,
    DEFECT_LABELS, ROBUST_THERMAL_FEATURES,
)
from weldguard.data.manifest import build_manifest
from weldguard.data.split import create_split
from weldguard.thermal.features import extract_thermal_features_batch
from weldguard.sensor.features import extract_sensor_features_batch
from weldguard.audio.features import extract_audio_features_batch


def step_1_manifest():
    """Build or load manifest."""
    manifest_path = ARTIFACTS_DIR / "manifest.csv"
    if manifest_path.exists():
        print("Manifest already exists, loading...")
        return pd.read_csv(manifest_path)
    return build_manifest()


def step_2_split(manifest):
    """Create or load split."""
    train_path = SPLITS_DIR / "train.csv"
    val_path = SPLITS_DIR / "val.csv"
    if train_path.exists() and val_path.exists():
        print("Splits already exist, loading...")
        return pd.read_csv(train_path), pd.read_csv(val_path)
    return create_split(manifest)


def step_3_features(manifest):
    """Extract or load features from all modalities."""
    thermal_path = FEATURES_DIR / "thermal_features.pkl"
    sensor_path = FEATURES_DIR / "sensor_features.pkl"
    audio_path = FEATURES_DIR / "audio_features.pkl"

    if thermal_path.exists():
        print("Loading cached thermal features...")
        thermal_df = pd.read_pickle(thermal_path)
    else:
        print("\n>>> Extracting THERMAL features (this takes ~20 min)...")
        thermal_df = extract_thermal_features_batch(manifest, sample_every=5)

    if sensor_path.exists():
        print("Loading cached sensor features...")
        sensor_df = pd.read_pickle(sensor_path)
    else:
        print("\n>>> Extracting SENSOR features...")
        sensor_df = extract_sensor_features_batch(manifest)

    if audio_path.exists():
        print("Loading cached audio features...")
        audio_df = pd.read_pickle(audio_path)
    else:
        print("\n>>> Extracting AUDIO features...")
        audio_df = extract_audio_features_batch(manifest)

    return thermal_df, sensor_df, audio_df


def _filter_robust_thermal(df):
    """Keep only config-invariant thermal features from a dataframe."""
    keep = ["run_id"] + [c for c in ROBUST_THERMAL_FEATURES if c in df.columns]
    return df[keep]


def _train_model_pair(X_train, y_train_bin, y_train_multi, X_val, y_val_bin, y_val_multi,
                      label_to_int, int_to_label, unique_labels, model_name):
    """Train binary + multi-class pair with calibration and coherence evaluation."""
    good_weld_code = unique_labels[0]

    # ── Binary classifier ──
    print(f"\n>>> Training {model_name} BINARY classifier...")
    spw = (len(y_train_bin) - y_train_bin.sum()) / max(y_train_bin.sum(), 1)
    binary_clf = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.08,
        scale_pos_weight=spw,
        min_child_weight=8,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0.15,
        reg_alpha=0.15,
        reg_lambda=1.2,
        random_state=SEED,
        eval_metric="logloss",
    )
    binary_clf.fit(X_train, y_train_bin)

    # Calibrate
    print(f">>> Calibrating {model_name} binary probabilities...")
    cal_binary = CalibratedClassifierCV(binary_clf, cv=5, method="isotonic")
    cal_binary.fit(X_train, y_train_bin)

    # Optimize threshold on val
    p_defect_val = cal_binary.predict_proba(X_val)[:, 1]
    best_f1, best_thresh = 0, 0.5
    for thresh in np.arange(0.3, 0.85, 0.01):
        preds = (p_defect_val >= thresh).astype(int)
        f1 = f1_score(y_val_bin, preds)
        if f1 > best_f1:
            best_f1, best_thresh = f1, thresh

    y_pred_binary = (p_defect_val >= best_thresh).astype(int)
    print(f"\n{'='*60}")
    print(f"{model_name} BINARY RESULTS (threshold={best_thresh:.2f})")
    print(f"{'='*60}")
    print(f"F1 (defect): {f1_score(y_val_bin, y_pred_binary):.4f}")
    print(f"Precision:   {precision_score(y_val_bin, y_pred_binary):.4f}")
    print(f"Recall:      {recall_score(y_val_bin, y_pred_binary):.4f}")
    try:
        print(f"ROC-AUC:     {roc_auc_score(y_val_bin, p_defect_val):.4f}")
    except ValueError as e:
        print(f"ROC-AUC:     N/A ({e})")
    print(f"Confusion matrix:\n{confusion_matrix(y_val_bin, y_pred_binary)}")

    # ── Multi-class classifier ──
    print(f"\n>>> Training {model_name} MULTI-CLASS classifier...")
    y_train_enc = np.array([label_to_int[l] for l in y_train_multi])
    sample_weights = compute_sample_weight("balanced", y_train_enc)

    multi_clf = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.08,
        min_child_weight=8,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0.15,
        reg_alpha=0.15,
        reg_lambda=1.2,
        random_state=SEED,
        eval_metric="mlogloss",
        num_class=len(unique_labels),
    )
    multi_clf.fit(X_train, y_train_enc, sample_weight=sample_weights)

    # Coherence evaluation
    y_pred_multi_enc = multi_clf.predict(X_val)
    y_pred_multi_raw = [int_to_label[i] for i in y_pred_multi_enc]
    multi_proba = multi_clf.predict_proba(X_val)
    y_pred_multi_coherent = []
    for idx in range(len(X_val)):
        is_defect = p_defect_val[idx] >= best_thresh
        raw_code = y_pred_multi_raw[idx]
        if not is_defect:
            y_pred_multi_coherent.append(good_weld_code)
        elif raw_code != good_weld_code:
            y_pred_multi_coherent.append(raw_code)
        else:
            proba = multi_proba[idx]
            for enc_i in np.argsort(proba)[::-1]:
                c = int_to_label[int(enc_i)]
                if c != good_weld_code:
                    y_pred_multi_coherent.append(c)
                    break

    print(f"\n{'='*60}")
    print(f"{model_name} MULTI-CLASS RESULTS (with coherence)")
    print(f"{'='*60}")
    target_names = [f"{str(l).zfill(2)} ({DEFECT_LABELS.get(str(l).zfill(2), '?')})" for l in unique_labels]
    print(classification_report(y_val_multi, y_pred_multi_coherent, target_names=target_names, zero_division=0))
    macro_f1 = f1_score(y_val_multi, y_pred_multi_coherent, average="macro", zero_division=0)
    binary_f1 = f1_score(y_val_bin, y_pred_binary)
    final_score = 0.6 * binary_f1 + 0.4 * macro_f1

    print(f"Macro F1: {macro_f1:.4f}")
    print(f"FINAL SCORE = 0.6 x {binary_f1:.4f} + 0.4 x {macro_f1:.4f} = {final_score:.4f}")

    return (cal_binary, multi_clf, best_thresh, binary_f1, macro_f1, final_score,
            p_defect_val, y_pred_binary, y_pred_multi_coherent, y_pred_multi_raw, multi_proba)


def step_4_train(manifest, train_df, val_df, thermal_df, sensor_df, audio_df):
    """Train primary (thermal+audio) and boosted (all 3) models on ALL data."""

    # ── Label encoding (shared across models) ──
    all_codes = sorted(set(manifest["raw_code"]))
    label_to_int = {l: i for i, l in enumerate(all_codes)}
    int_to_label = {i: l for l, i in label_to_int.items()}
    unique_labels = all_codes

    # ── Filter thermal to robust features only ──
    thermal_robust = _filter_robust_thermal(thermal_df)
    audio_cols = [c for c in audio_df.columns if c != "run_id"]
    sensor_cols = [c for c in sensor_df.columns if c != "run_id"]

    # ── PRIMARY MODEL: robust thermal + audio (no sensor) ──
    # Trained on ALL data for best generalization
    print("\n" + "=" * 60)
    print("TRAINING PRIMARY MODEL (robust thermal + audio)")
    print("=" * 60)

    all_primary = manifest[["run_id", "raw_code", "is_defect"]].merge(
        thermal_robust, on="run_id", how="left"
    ).merge(audio_df, on="run_id", how="left")

    meta_cols = {"run_id", "raw_code", "is_defect"}
    primary_feat_cols = [c for c in all_primary.columns if c not in meta_cols]

    # Train on ALL data
    X_all = all_primary[primary_feat_cols].fillna(0).values
    y_all_bin = all_primary["is_defect"].values
    y_all_multi = all_primary["raw_code"].values

    # But evaluate on val split
    val_primary = val_df[["run_id", "raw_code", "is_defect"]].merge(
        thermal_robust, on="run_id", how="left"
    ).merge(audio_df, on="run_id", how="left")
    X_val_p = val_primary[primary_feat_cols].fillna(0).values
    y_val_bin_p = val_primary["is_defect"].values
    y_val_multi_p = val_primary["raw_code"].values

    (p_cal_bin, p_multi, p_thresh, p_bf1, p_mf1, p_fs,
     p_defect_val, p_pred_bin, p_pred_coh, p_pred_raw, p_proba) = _train_model_pair(
        X_all, y_all_bin, y_all_multi,
        X_val_p, y_val_bin_p, y_val_multi_p,
        label_to_int, int_to_label, unique_labels, "PRIMARY"
    )

    # ── BOOSTED MODEL: robust thermal + audio + sensor ──
    print("\n" + "=" * 60)
    print("TRAINING BOOSTED MODEL (robust thermal + audio + sensor)")
    print("=" * 60)

    all_boosted = manifest[["run_id", "raw_code", "is_defect"]].merge(
        thermal_robust, on="run_id", how="left"
    ).merge(audio_df, on="run_id", how="left"
    ).merge(sensor_df, on="run_id", how="left")

    boosted_feat_cols = [c for c in all_boosted.columns if c not in meta_cols]

    X_all_b = all_boosted[boosted_feat_cols].fillna(0).values
    y_all_bin_b = all_boosted["is_defect"].values
    y_all_multi_b = all_boosted["raw_code"].values

    val_boosted = val_df[["run_id", "raw_code", "is_defect"]].merge(
        thermal_robust, on="run_id", how="left"
    ).merge(audio_df, on="run_id", how="left"
    ).merge(sensor_df, on="run_id", how="left")
    X_val_b = val_boosted[boosted_feat_cols].fillna(0).values
    y_val_bin_b = val_boosted["is_defect"].values
    y_val_multi_b = val_boosted["raw_code"].values

    (b_cal_bin, b_multi, b_thresh, b_bf1, b_mf1, b_fs,
     _, _, _, _, _) = _train_model_pair(
        X_all_b, y_all_bin_b, y_all_multi_b,
        X_val_b, y_val_bin_b, y_val_multi_b,
        label_to_int, int_to_label, unique_labels, "BOOSTED"
    )

    # ── Save all models ──
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Primary
    with open(MODELS_DIR / "primary_binary_clf.pkl", "wb") as f:
        pickle.dump(p_cal_bin, f)
    with open(MODELS_DIR / "primary_multi_clf.pkl", "wb") as f:
        pickle.dump(p_multi, f)
    with open(MODELS_DIR / "primary_feature_cols.pkl", "wb") as f:
        pickle.dump(primary_feat_cols, f)
    with open(MODELS_DIR / "primary_threshold.pkl", "wb") as f:
        pickle.dump(p_thresh, f)

    # Boosted
    with open(MODELS_DIR / "boosted_binary_clf.pkl", "wb") as f:
        pickle.dump(b_cal_bin, f)
    with open(MODELS_DIR / "boosted_multi_clf.pkl", "wb") as f:
        pickle.dump(b_multi, f)
    with open(MODELS_DIR / "boosted_feature_cols.pkl", "wb") as f:
        pickle.dump(boosted_feat_cols, f)
    with open(MODELS_DIR / "boosted_threshold.pkl", "wb") as f:
        pickle.dump(b_thresh, f)

    # Unified (backward compat — same as primary for now)
    with open(MODELS_DIR / "binary_clf.pkl", "wb") as f:
        pickle.dump(p_cal_bin, f)
    with open(MODELS_DIR / "multi_clf.pkl", "wb") as f:
        pickle.dump(p_multi, f)
    with open(MODELS_DIR / "feature_cols.pkl", "wb") as f:
        pickle.dump(primary_feat_cols, f)
    with open(MODELS_DIR / "best_threshold.pkl", "wb") as f:
        pickle.dump(p_thresh, f)

    # Label maps (shared)
    with open(MODELS_DIR / "label_maps.pkl", "wb") as f:
        pickle.dump({"label_to_int": label_to_int, "int_to_label": int_to_label}, f)

    # ── Save validation predictions for dashboard ──
    val_predictions = {
        "run_ids": val_primary["run_id"].tolist(),
        "y_true_binary": y_val_bin_p.tolist(),
        "y_true_multi": y_val_multi_p.tolist(),
        "p_defect": p_defect_val.tolist(),
        "y_pred_binary": p_pred_bin.tolist(),
        "y_pred_multi_coherent": [int(x) if isinstance(x, (np.integer, int)) else x for x in p_pred_coh],
        "y_pred_multi_raw": [int(x) if isinstance(x, (np.integer, int)) else x for x in p_pred_raw],
        "multi_proba": p_proba.tolist(),
        "best_threshold": float(p_thresh),
        "unique_labels": [int(x) if isinstance(x, (np.integer, int)) else x for x in unique_labels],
        "feature_cols": primary_feat_cols,
        "binary_f1": float(p_bf1),
        "macro_f1": float(p_mf1),
        "final_score": float(p_fs),
    }
    with open(MODELS_DIR / "val_predictions.pkl", "wb") as f:
        pickle.dump(val_predictions, f)

    print(f"\nAll models saved to {MODELS_DIR}/")
    print(f"  Primary: {len(primary_feat_cols)} features, threshold={p_thresh:.2f}")
    print(f"  Boosted: {len(boosted_feat_cols)} features, threshold={b_thresh:.2f}")


def main():
    print("=" * 60)
    print("WELDGUARD TRAINING PIPELINE")
    print("=" * 60)

    manifest = step_1_manifest()
    train_df, val_df = step_2_split(manifest)
    thermal_df, sensor_df, audio_df = step_3_features(manifest)
    step_4_train(manifest, train_df, val_df, thermal_df, sensor_df, audio_df)

    print("\nDone!")


if __name__ == "__main__":
    main()
