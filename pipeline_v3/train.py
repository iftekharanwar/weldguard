"""One-command training for pipeline_v3.

Steps:
1. Build manifest (reuse industry_av_model.data)
2. Load cached base features from industry_av_model
3. Load cached deep features from industry_av_model (if available)
4. Extract enhanced features (~60 new) with caching
5. Compute cross-feature ratios
6. Merge all feature sets
7. Run OOF stacking (5-fold CV with XGB + ET + LGBM → LogReg meta)
8. Print comprehensive metrics, save artifacts

Usage:
    python -m pipeline_v3.train
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    ARTIFACTS_DIR,
    DEFAULT_DATA_ROOT,
    INDUSTRY_AV_ARTIFACTS,
    INDUSTRY_AV_DEEP_ARTIFACTS,
    N_SPLITS,
    SEED,
    VIDEO_SAMPLE_EVERY,
)
from .features import (
    compute_cross_feature_ratios,
    extract_enhanced_feature_table,
)
from .modeling import cross_validate_and_fit, save_metrics_json

# Reuse data utilities from industry_av_model
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from industry_av_model.data import build_training_manifest, summarize_manifest
from industry_av_model.features import extract_feature_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train pipeline_v3 stacking ensemble")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--force-enhanced", action="store_true", help="Recompute enhanced features")
    parser.add_argument("--force-base", action="store_true", help="Recompute base features (slow)")
    parser.add_argument("--no-deep", action="store_true", help="Skip deep features even if cached")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(SEED)

    art: Path = args.artifacts_dir
    art.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PIPELINE V3: STACKING ENSEMBLE TRAINING")
    print("=" * 72)
    print(f"Data root      : {args.data_root}")
    print(f"Artifacts dir  : {art}")
    print(f"CV splits      : {args.n_splits}")

    # ── 1. Manifest ──
    manifest_path = art / "train_manifest.csv"
    manifest = build_training_manifest(args.data_root, save_path=manifest_path)
    print("\nManifest summary:")
    for k, v in summarize_manifest(manifest).items():
        print(f"  {k}: {v}")

    # Filter to runs with both video and audio
    before = len(manifest)
    manifest = manifest[(manifest["avi_exists"] == 1) & (manifest["flac_exists"] == 1)].copy()
    manifest = manifest.drop_duplicates(subset=["run_id"]).reset_index(drop=True)
    after = len(manifest)
    print(f"\nUsing {after}/{before} runs with both video+audio")

    # ── 2. Load cached base features ──
    print("\n--- Base AV features ---")
    # Try cached from industry_av_model first
    base_cache_industry = INDUSTRY_AV_ARTIFACTS / "train_features_av.pkl"
    base_cache_deep = INDUSTRY_AV_DEEP_ARTIFACTS / "train_features_base.pkl"
    base_cache_local = art / "train_features_base.pkl"

    base_df = None
    for cache in [base_cache_industry, base_cache_deep, base_cache_local]:
        if cache.exists() and not args.force_base:
            try:
                base_df = pd.read_pickle(cache)
                if "run_id" in base_df.columns:
                    print(f"  Loaded base features from cache: {cache}")
                    print(f"  Shape: {base_df.shape}")
                    break
                else:
                    base_df = None
            except Exception:
                base_df = None

    if base_df is None:
        print("  Extracting base features from scratch (this will take ~2 hours)...")
        base_df = extract_feature_table(
            manifest=manifest,
            id_col="run_id",
            avi_col="avi_path",
            flac_col="flac_path",
            sample_every=VIDEO_SAMPLE_EVERY,
            cache_path=base_cache_local,
            force=True,
            log_every=25,
        )
        print(f"  Base features shape: {base_df.shape}")

    # ── 3. Load cached deep features (optional) ──
    deep_df = None
    if not args.no_deep:
        print("\n--- Deep features ---")
        deep_cache = INDUSTRY_AV_DEEP_ARTIFACTS / "train_features_deep.pkl"
        if deep_cache.exists():
            try:
                deep_df = pd.read_pickle(deep_cache)
                if "run_id" in deep_df.columns:
                    print(f"  Loaded deep features from cache: {deep_cache}")
                    print(f"  Shape: {deep_df.shape}")
                else:
                    deep_df = None
            except Exception:
                deep_df = None

        if deep_df is None:
            print("  Deep features not available (skipping — needs PyTorch)")
    else:
        print("\n--- Deep features skipped (--no-deep) ---")

    # ── 4. Extract enhanced features ──
    print("\n--- Enhanced features ---")
    enhanced_cache = art / "enhanced_features.pkl"
    enhanced_df = extract_enhanced_feature_table(
        manifest=manifest,
        id_col="run_id",
        avi_col="avi_path",
        sample_every=VIDEO_SAMPLE_EVERY,
        cache_path=enhanced_cache,
        force=args.force_enhanced,
        log_every=50,
    )
    print(f"  Enhanced features shape: {enhanced_df.shape}")

    # ── 5. Compute cross-feature ratios ──
    print("\n--- Cross-feature ratios ---")
    ratio_rows: list[dict] = []
    base_dict_by_id = {}
    enhanced_dict_by_id = {}

    # Index base and enhanced by run_id
    for _, row in base_df.iterrows():
        rid = row["run_id"]
        base_dict_by_id[rid] = row.drop("run_id").to_dict()

    for _, row in enhanced_df.iterrows():
        rid = row["run_id"]
        enhanced_dict_by_id[rid] = row.drop("run_id").to_dict()

    for _, row in manifest.iterrows():
        rid = row["run_id"]
        base_feats = base_dict_by_id.get(rid, {})
        enh_feats = enhanced_dict_by_id.get(rid, {})
        ratios = compute_cross_feature_ratios(base_feats, enh_feats)
        ratios["run_id"] = rid
        ratio_rows.append(ratios)

    ratio_df = pd.DataFrame(ratio_rows).fillna(0.0)
    ratio_cols = sorted([c for c in ratio_df.columns if c != "run_id"])
    ratio_df = ratio_df[["run_id"] + ratio_cols]
    print(f"  Ratio features shape: {ratio_df.shape}")

    # ── 6. Merge all feature sets ──
    print("\n--- Merging all features ---")
    merged = manifest[["run_id", "raw_code", "is_defect", "group_id"]].copy()
    merged = merged.merge(base_df, on="run_id", how="left")

    if deep_df is not None:
        merged = merged.merge(deep_df, on="run_id", how="left")

    merged = merged.merge(enhanced_df, on="run_id", how="left")
    merged = merged.merge(ratio_df, on="run_id", how="left")
    merged = merged.fillna(0.0)

    meta_cols = {"run_id", "raw_code", "is_defect", "group_id"}
    feature_cols = [c for c in merged.columns if c not in meta_cols]
    X_df = merged[feature_cols]
    y_code = merged["raw_code"].astype(str).str.zfill(2).to_numpy()
    groups = merged["group_id"].astype(str).to_numpy()

    print(f"  Final training matrix: n={len(X_df)}, d={len(feature_cols)}")
    n_base = len([c for c in base_df.columns if c != "run_id"])
    n_deep = len([c for c in deep_df.columns if c != "run_id"]) if deep_df is not None else 0
    n_enh = len([c for c in enhanced_df.columns if c != "run_id"])
    n_ratio = len([c for c in ratio_df.columns if c != "run_id"])
    print(f"    base={n_base}, deep={n_deep}, enhanced={n_enh}, ratios={n_ratio}")

    # ── 7. Run stacking CV ──
    print("\n--- Stacking Cross-Validation ---")
    bundle, cv_result = cross_validate_and_fit(
        X_df=X_df,
        y_code=y_code,
        groups=groups,
        seed=SEED,
        n_splits=args.n_splits,
    )

    # ── 8. Save artifacts ──
    model_path = art / "model_bundle.pkl"
    with model_path.open("wb") as f:
        pickle.dump(bundle, f)

    metrics_path = art / "cv_metrics.json"
    save_metrics_json(cv_result.metrics, metrics_path)

    oof_df = pd.DataFrame({
        "run_id": merged["run_id"],
        "raw_code": y_code,
        "is_defect": merged["is_defect"].astype(int),
        "fold": cv_result.fold_assignments,
        "oof_p_defect_raw": cv_result.oof_p_defect_raw,
        "oof_p_defect": cv_result.oof_p_defect_cal,
        "oof_pred_code": cv_result.oof_pred_code,
    })
    oof_df.to_csv(art / "oof_predictions.csv", index=False)

    # ── Print results ──
    m = cv_result.metrics
    print("\n" + "=" * 72)
    print("OOF VALIDATION RESULTS (NO LEAKAGE)")
    print("=" * 72)
    print(f"Binary F1        : {m['binary_f1']:.4f}")
    print(f"Binary Precision : {m['binary_precision']:.4f}")
    print(f"Binary Recall    : {m['binary_recall']:.4f}")
    print(f"ROC-AUC          : {m['binary_roc_auc']:.4f}")
    print(f"PR-AUC           : {m['binary_pr_auc']:.4f}")
    print(f"Type Macro-F1    : {m['type_macro_f1']:.4f}")
    print(f"Type Weighted-F1 : {m['type_weighted_f1']:.4f}")
    print(f"FINAL SCORE      : {m['final_score']:.4f}")
    print(f"Threshold        : {cv_result.threshold:.4f}")

    # Per-class breakdown
    report = m.get("type_report", {})
    print("\nPer-class F1 scores:")
    for code in sorted([k for k in report if k not in {"accuracy", "macro avg", "weighted avg"}]):
        info = report[code]
        print(f"  {code}: P={info['precision']:.3f}  R={info['recall']:.3f}  F1={info['f1-score']:.3f}  n={int(info['support'])}")

    # Comparison with baseline
    baseline_score = 0.9240
    improvement = m["final_score"] - baseline_score
    print(f"\nBaseline (deep_av)   : {baseline_score:.4f}")
    print(f"Pipeline V3          : {m['final_score']:.4f}")
    print(f"Improvement          : {improvement:+.4f}")

    print(f"\nSaved artifacts:")
    print(f"  - {model_path}")
    print(f"  - {metrics_path}")
    print(f"  - {art / 'oof_predictions.csv'}")
    print(f"  - {enhanced_cache}")


if __name__ == "__main__":
    main()
