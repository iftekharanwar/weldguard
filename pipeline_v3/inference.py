"""One-command inference for pipeline_v3.

Steps:
1. Load model bundle from pipeline_v3/artifacts/model_bundle.pkl
2. Scan test directory for sample_XXXX folders
3. Extract base features (video+audio), deep features, enhanced features
4. Compute cross-feature ratios
5. Predict with stacking ensemble
6. Handle missing-video samples (audio-only fallback)
7. Output submission.csv

Usage:
    python -m pipeline_v3.inference
    python -m pipeline_v3.inference --test-dir /path/to/test_data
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
    INDUSTRY_AV_DEEP_ARTIFACTS,
    TEST_DIR,
    VALID_CODES,
    VIDEO_SAMPLE_EVERY,
)
from .features import (
    compute_cross_feature_ratios,
    extract_enhanced_feature_table,
)
from .modeling import predict_with_bundle

# Reuse from industry_av_model
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from industry_av_model.data import build_inference_manifest
from industry_av_model.features import extract_feature_table

# Try to import deep features (optional — needs PyTorch)
try:
    from industry_av_model.deep_features import extract_deep_feature_table
    HAS_DEEP = True
except Exception:
    HAS_DEEP = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline V3 inference")
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR)
    parser.add_argument(
        "--model-path", type=Path,
        default=ARTIFACTS_DIR / "model_bundle.pkl",
    )
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--expected-max-id", type=int, default=115,
                        help="Expected max sample ID (for filling missing)")
    parser.add_argument("--no-deep", action="store_true", help="Skip deep features")
    parser.add_argument("--force-features", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.model_path.exists():
        raise FileNotFoundError(f"Model bundle not found: {args.model_path}")

    print("=" * 72)
    print("PIPELINE V3: STACKING ENSEMBLE INFERENCE")
    print("=" * 72)

    # ── 1. Load model ──
    print(f"Loading model: {args.model_path}")
    with args.model_path.open("rb") as f:
        bundle = pickle.load(f)
    print(f"  Version: {bundle.get('version', 'unknown')}")
    print(f"  Features: {len(bundle['feature_cols'])}")
    print(f"  Threshold: {bundle['threshold']:.4f}")

    # ── 2. Scan test directory ──
    manifest = build_inference_manifest(args.test_dir)
    print(f"\nFound {len(manifest)} samples in {args.test_dir}")
    n_no_video = (manifest["avi_exists"] == 0).sum()
    n_no_audio = (manifest["flac_exists"] == 0).sum()
    if n_no_video > 0:
        print(f"  WARNING: {n_no_video} samples missing video (audio-only fallback)")
    if n_no_audio > 0:
        print(f"  WARNING: {n_no_audio} samples missing audio")

    art = args.artifacts_dir

    # ── 3. Extract base features ──
    print("\n--- Base AV features ---")
    # Try to reuse cached test features from industry_av_model
    test_base_cache_industry = INDUSTRY_AV_DEEP_ARTIFACTS / "test_features_base.pkl"
    test_base_cache_local = art / "test_features_base.pkl"

    base_df = None
    for cache in [test_base_cache_industry, test_base_cache_local]:
        if cache.exists() and not args.force_features:
            try:
                base_df = pd.read_pickle(cache)
                if "sample_id" in base_df.columns and len(base_df) == len(manifest):
                    print(f"  Loaded from cache: {cache}")
                    break
                else:
                    base_df = None
            except Exception:
                base_df = None

    if base_df is None:
        base_df = extract_feature_table(
            manifest=manifest,
            id_col="sample_id",
            avi_col="avi_path",
            flac_col="flac_path",
            sample_every=VIDEO_SAMPLE_EVERY,
            cache_path=test_base_cache_local,
            force=args.force_features,
            log_every=10,
        )
    print(f"  Shape: {base_df.shape}")

    # ── 4. Deep features (optional) ──
    deep_df = None
    if not args.no_deep and HAS_DEEP:
        print("\n--- Deep features ---")
        test_deep_cache = INDUSTRY_AV_DEEP_ARTIFACTS / "test_features_deep.pkl"
        test_deep_local = art / "test_features_deep.pkl"

        for cache in [test_deep_cache, test_deep_local]:
            if cache.exists() and not args.force_features:
                try:
                    deep_df = pd.read_pickle(cache)
                    if "sample_id" in deep_df.columns and len(deep_df) == len(manifest):
                        print(f"  Loaded from cache: {cache}")
                        break
                    else:
                        deep_df = None
                except Exception:
                    deep_df = None

        if deep_df is None:
            deep_df = extract_deep_feature_table(
                manifest=manifest,
                id_col="sample_id",
                avi_col="avi_path",
                flac_col="flac_path",
                cache_path=test_deep_local,
                force=args.force_features,
                log_every=10,
                device=args.device,
            )
        print(f"  Shape: {deep_df.shape}")
    else:
        print("\n--- Deep features skipped ---")

    # ── 5. Enhanced features ──
    print("\n--- Enhanced features ---")
    enhanced_cache = art / "test_enhanced_features.pkl"
    enhanced_df = extract_enhanced_feature_table(
        manifest=manifest,
        id_col="sample_id",
        avi_col="avi_path",
        sample_every=VIDEO_SAMPLE_EVERY,
        cache_path=enhanced_cache,
        force=args.force_features,
        log_every=10,
    )
    print(f"  Shape: {enhanced_df.shape}")

    # ── 6. Cross-feature ratios ──
    print("\n--- Cross-feature ratios ---")
    base_dict_by_id = {}
    enhanced_dict_by_id = {}

    for _, row in base_df.iterrows():
        sid = row["sample_id"]
        base_dict_by_id[sid] = row.drop("sample_id").to_dict()

    for _, row in enhanced_df.iterrows():
        sid = row["sample_id"]
        enhanced_dict_by_id[sid] = row.drop("sample_id").to_dict()

    ratio_rows: list[dict] = []
    for _, row in manifest.iterrows():
        sid = row["sample_id"]
        base_feats = base_dict_by_id.get(sid, {})
        enh_feats = enhanced_dict_by_id.get(sid, {})
        ratios = compute_cross_feature_ratios(base_feats, enh_feats)
        ratios["sample_id"] = sid
        ratio_rows.append(ratios)

    ratio_df = pd.DataFrame(ratio_rows).fillna(0.0)
    ratio_cols = sorted([c for c in ratio_df.columns if c != "sample_id"])
    ratio_df = ratio_df[["sample_id"] + ratio_cols]
    print(f"  Shape: {ratio_df.shape}")

    # ── 7. Merge all features ──
    feats = base_df.merge(enhanced_df, on="sample_id", how="left")
    if deep_df is not None:
        feats = feats.merge(deep_df, on="sample_id", how="left")
    feats = feats.merge(ratio_df, on="sample_id", how="left")
    feats = feats.fillna(0.0)

    print(f"\n  Final feature matrix: {feats.shape}")

    # ── 8. Predict ──
    print("\n--- Predicting ---")
    pred = predict_with_bundle(bundle, feats.drop(columns=["sample_id"]))

    pred_df = pd.DataFrame({
        "sample_id": feats["sample_id"].astype(str),
        "pred_label_code": pd.Series(pred["pred_label_code"]).astype(str).str.zfill(2),
        "p_defect": pd.Series(pred["p_defect"]).astype(float),
    })

    # ── 9. Fill missing sample IDs for complete submission ──
    exp_ids = [f"sample_{i:04d}" for i in range(1, args.expected_max_id + 1)]
    by_id = {r.sample_id: (r.pred_label_code, float(r.p_defect))
             for r in pred_df.itertuples(index=False)}

    rows = []
    missing = []
    for sid in exp_ids:
        if sid in by_id:
            c, p = by_id[sid]
        else:
            missing.append(sid)
            c, p = "00", 0.12  # conservative fallback for missing samples
        rows.append({"sample_id": sid, "pred_label_code": c, "p_defect": p})

    out = pd.DataFrame(rows)

    # ── 10. Validate and save ──
    if out["sample_id"].duplicated().any():
        dupes = out[out["sample_id"].duplicated(keep=False)]["sample_id"].tolist()
        raise ValueError(f"Duplicate sample_id values: {dupes}")

    bad_codes = out[~out["pred_label_code"].isin(VALID_CODES)]
    if len(bad_codes) > 0:
        raise ValueError(f"Invalid prediction codes:\n{bad_codes}")

    if ((out["p_defect"] < 0) | (out["p_defect"] > 1)).any():
        raise ValueError("p_defect out of [0,1] range")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    print("\n" + "=" * 72)
    print("SUBMISSION SAVED")
    print("=" * 72)
    print(f"  File: {args.output}")
    print(f"  Rows: {len(out)}")
    if missing:
        print(f"  Missing samples filled with fallback: {len(missing)}")
        print(f"    {', '.join(missing)}")
    print(f"\nCode distribution:")
    print(out["pred_label_code"].value_counts().sort_index().to_string())
    print(f"\np_defect stats:")
    print(f"  mean={out['p_defect'].mean():.3f}  std={out['p_defect'].std():.3f}")
    print(f"  min={out['p_defect'].min():.3f}  max={out['p_defect'].max():.3f}")


if __name__ == "__main__":
    main()
