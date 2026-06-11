from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT_ARTIFACTS_DIR, DEFAULT_DATA_ROOT, N_SPLITS, SEED, VIDEO_SAMPLE_EVERY
from .data import build_training_manifest, summarize_manifest
from .features import extract_feature_table
from .modeling import cross_validate_and_fit, save_metrics_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train industry-grade AV-only weld defect model")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Dataset root containing good_weld and defect folder")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR, help="Output folder for manifest/features/model")
    parser.add_argument("--sample-every", type=int, default=VIDEO_SAMPLE_EVERY, help="Process every Nth video frame")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS, help="StratifiedGroupKFold splits")
    parser.add_argument("--force-features", action="store_true", help="Recompute feature cache even if it exists")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    np.random.seed(SEED)
    artifacts_dir: Path = args.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("INDUSTRY AV TRAINING (NO SENSOR CSV)")
    print("=" * 72)
    print(f"Data root      : {args.data_root}")
    print(f"Artifacts dir  : {artifacts_dir}")
    print(f"Video sampling : every {args.sample_every} frame")
    print(f"CV splits      : {args.n_splits}")

    manifest_path = artifacts_dir / "train_manifest.csv"
    manifest = build_training_manifest(args.data_root, save_path=manifest_path)
    print("\nManifest summary:")
    for k, v in summarize_manifest(manifest).items():
        print(f"  - {k}: {v}")

    # AV-only training requires both modalities present.
    before = len(manifest)
    manifest = manifest[(manifest["avi_exists"] == 1) & (manifest["flac_exists"] == 1)].copy()
    manifest = manifest.drop_duplicates(subset=["run_id"]).reset_index(drop=True)
    after = len(manifest)
    print(f"\nUsing {after}/{before} runs with both video+audio available")

    features_path = artifacts_dir / "train_features_av.pkl"
    feature_df = extract_feature_table(
        manifest=manifest,
        id_col="run_id",
        avi_col="avi_path",
        flac_col="flac_path",
        sample_every=args.sample_every,
        cache_path=features_path,
        force=args.force_features,
        log_every=25,
    )

    merged = manifest[["run_id", "raw_code", "is_defect", "group_id"]].merge(feature_df, on="run_id", how="left")
    merged = merged.fillna(0.0)

    feature_cols = [c for c in merged.columns if c not in {"run_id", "raw_code", "is_defect", "group_id"}]
    X_df = merged[feature_cols]
    y_code = merged["raw_code"].astype(str).str.zfill(2).to_numpy()
    groups = merged["group_id"].astype(str).to_numpy()

    print(f"\nTraining matrix: n={len(X_df)}, d={len(feature_cols)}")

    bundle, cv_result = cross_validate_and_fit(
        X_df=X_df,
        y_code=y_code,
        groups=groups,
        seed=SEED,
        n_splits=args.n_splits,
    )

    model_path = artifacts_dir / "industry_av_model.pkl"
    with model_path.open("wb") as f:
        pickle.dump(bundle, f)

    metrics_path = artifacts_dir / "cv_metrics.json"
    save_metrics_json(cv_result.metrics, metrics_path)

    oof_df = pd.DataFrame(
        {
            "run_id": merged["run_id"],
            "raw_code": y_code,
            "is_defect": merged["is_defect"].astype(int),
            "fold": cv_result.fold_assignments,
            "oof_p_defect_raw": cv_result.oof_p_defect_raw,
            "oof_p_defect": cv_result.oof_p_defect_cal,
            "oof_pred_code": cv_result.oof_pred_code,
        }
    )
    oof_df.to_csv(artifacts_dir / "oof_predictions.csv", index=False)

    runbook = {
        "model_path": str(model_path),
        "manifest_path": str(manifest_path),
        "feature_cache": str(features_path),
        "oof_path": str(artifacts_dir / "oof_predictions.csv"),
        "metrics_path": str(metrics_path),
        "sample_every": int(args.sample_every),
        "n_splits": int(args.n_splits),
    }
    pd.Series(runbook).to_json(artifacts_dir / "runbook.json", indent=2)

    m = cv_result.metrics
    print("\n" + "=" * 72)
    print("OOF VALIDATION (NO LEAKAGE)")
    print("=" * 72)
    print(f"Binary F1        : {m['binary_f1']:.4f}")
    print(f"Binary Precision : {m['binary_precision']:.4f}")
    print(f"Binary Recall    : {m['binary_recall']:.4f}")
    print(f"ROC-AUC          : {m['binary_roc_auc']:.4f}")
    print(f"PR-AUC           : {m['binary_pr_auc']:.4f}")
    print(f"Type Macro-F1    : {m['type_macro_f1']:.4f}")
    print(f"Final Score      : {m['final_score']:.4f}")
    print(f"Threshold        : {cv_result.threshold:.4f}")

    print("\nSaved artifacts:")
    print(f"  - {model_path}")
    print(f"  - {metrics_path}")
    print(f"  - {artifacts_dir / 'oof_predictions.csv'}")
    print(f"  - {features_path}")


if __name__ == "__main__":
    main()
