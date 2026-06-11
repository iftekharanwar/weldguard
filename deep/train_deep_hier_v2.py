from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT_DATA_ROOT, SEED
from .data import build_training_manifest, summarize_manifest
from .deep_features import extract_deep_feature_table
from .features import extract_feature_table
from .modeling_hier_v2 import save_metrics_json, train_hierarchical_v2_bundle


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train hierarchical deep AV model v2 (OOF-frozen)")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--artifacts-dir", type=Path, default=Path("/Users/iftekharanwar/Desktop/hack/industry_av_model/artifacts_deep_hier_v2"))
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--force-features", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(SEED)

    art = args.artifacts_dir
    art.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("TRAINING HIERARCHICAL DEEP AV MODEL V2 (STRICT OOF FREEZE)")
    print("=" * 72)

    manifest = build_training_manifest(args.data_root, save_path=art / "train_manifest.csv")
    print("Manifest:")
    for k, v in summarize_manifest(manifest).items():
        print(f"  - {k}: {v}")

    manifest = manifest[(manifest["avi_exists"] == 1) & (manifest["flac_exists"] == 1)].copy()
    manifest = manifest.drop_duplicates(subset=["run_id"]).reset_index(drop=True)

    base = extract_feature_table(
        manifest=manifest,
        id_col="run_id",
        avi_col="avi_path",
        flac_col="flac_path",
        sample_every=8,
        cache_path=art / "train_features_base.pkl",
        force=args.force_features,
        log_every=30,
    )

    deep = extract_deep_feature_table(
        manifest=manifest,
        id_col="run_id",
        avi_col="avi_path",
        flac_col="flac_path",
        cache_path=art / "train_features_deep.pkl",
        force=args.force_features,
        log_every=20,
        device=args.device,
    )

    merged = (
        manifest[["run_id", "raw_code", "is_defect", "group_id"]]
        .merge(base, on="run_id", how="left")
        .merge(deep, on="run_id", how="left")
        .fillna(0.0)
    )

    feat_cols = [c for c in merged.columns if c not in {"run_id", "raw_code", "is_defect", "group_id"}]
    X_df = merged[feat_cols]
    y_code = merged["raw_code"].astype(str).str.zfill(2).to_numpy()
    groups = merged["group_id"].astype(str).to_numpy()

    print(f"Training matrix n={len(X_df)} d={len(feat_cols)}")

    bundle, cv = train_hierarchical_v2_bundle(
        X_df=X_df,
        y_code=y_code,
        groups=groups,
        n_splits=args.n_splits,
        seed=SEED,
    )

    with (art / "industry_av_deep_hier_v2_model.pkl").open("wb") as f:
        pickle.dump(bundle, f)

    save_metrics_json(cv.metrics, art / "cv_metrics.json")

    oof = pd.DataFrame(
        {
            "run_id": merged["run_id"],
            "raw_code": y_code,
            "is_defect": merged["is_defect"].astype(int),
            "fold": cv.fold_assignments,
            "oof_p_defect_raw": cv.oof_p_defect_raw,
            "oof_p_defect": cv.oof_p_defect,
            "oof_pred_code": cv.oof_pred_code,
        }
    )
    oof.to_csv(art / "oof_predictions.csv", index=False)

    m = cv.metrics
    print("\nOOF metrics (training-only):")
    print(f"  binary_f1: {m['binary_f1']:.4f}")
    print(f"  type_macro_f1: {m['type_macro_f1']:.4f}")
    print(f"  final_score: {m['final_score']:.4f}")
    print(f"  frozen_threshold: {cv.threshold:.4f}")
    print(f"  frozen_alpha_ovr: {cv.alpha_ovr:.4f}")


if __name__ == "__main__":
    main()
