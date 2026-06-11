from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

from .config import DEFAULT_ARTIFACTS_DIR, VALID_CODES, VIDEO_SAMPLE_EVERY
from .data import build_inference_manifest
from .features import extract_feature_table
from .modeling import predict_with_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with industry AV model")
    parser.add_argument("--test-dir", type=Path, required=True, help="Anonymized test_data directory")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR / "industry_av_model.pkl",
        help="Trained model artifact",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("submission_industry_av.csv"),
        help="Submission CSV path",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="Optional feature cache for test extraction",
    )
    parser.add_argument("--sample-every", type=int, default=VIDEO_SAMPLE_EVERY, help="Video frame sampling")
    parser.add_argument("--force-features", action="store_true", help="Force recompute test features")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model_path.exists():
        raise FileNotFoundError(f"Model file not found: {args.model_path}")

    print(f"Loading model: {args.model_path}")
    with args.model_path.open("rb") as f:
        bundle = pickle.load(f)

    manifest = build_inference_manifest(args.test_dir)
    print(f"Found {len(manifest)} samples in {args.test_dir}")

    test_features = extract_feature_table(
        manifest=manifest,
        id_col="sample_id",
        avi_col="avi_path",
        flac_col="flac_path",
        sample_every=args.sample_every,
        cache_path=args.cache_path,
        force=args.force_features,
        log_every=10,
    )

    pred = predict_with_bundle(bundle, test_features.drop(columns=["sample_id"]))

    out = pd.DataFrame(
        {
            "sample_id": test_features["sample_id"].astype(str),
            "pred_label_code": pd.Series(pred["pred_label_code"]).astype(str).str.zfill(2),
            "p_defect": pd.Series(pred["p_defect"]).astype(float),
        }
    )

    out = out.sort_values("sample_id").reset_index(drop=True)

    if out["sample_id"].duplicated().any():
        dupes = out[out["sample_id"].duplicated(keep=False)]["sample_id"].tolist()
        raise ValueError(f"Duplicate sample_id values in output: {dupes}")

    bad_codes = out[~out["pred_label_code"].isin(VALID_CODES)]
    if len(bad_codes) > 0:
        raise ValueError(f"Invalid prediction codes generated:\n{bad_codes}")

    if ((out["p_defect"] < 0) | (out["p_defect"] > 1)).any():
        raise ValueError("p_defect out of [0,1] range")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    print("\nSaved submission:")
    print(f"  {args.output}")
    print(f"Rows: {len(out)}")
    if len(out) != 90:
        print("WARNING: expected 90 rows for official test_data, row count differs.")
    print("Code distribution:")
    print(out["pred_label_code"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
