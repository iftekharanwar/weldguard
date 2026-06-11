from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

from .data import build_inference_manifest
from .deep_features import extract_deep_feature_table
from .features import extract_feature_table
from .modeling_hier_v2 import predict_hierarchical_v2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inference for hierarchical deep AV model v2")
    p.add_argument("--test-dir", type=Path, required=True)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--artifacts-dir", type=Path, default=Path("/Users/iftekharanwar/Desktop/hack/industry_av_model/artifacts_deep_hier_v2"))
    p.add_argument("--output", type=Path, default=Path("/Users/iftekharanwar/Desktop/hack/submission_industry_av_deep_hier_v2_115.csv"))
    p.add_argument("--expected-max-id", type=int, default=115)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--force-features", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with args.model_path.open("rb") as f:
        bundle = pickle.load(f)

    manifest = build_inference_manifest(args.test_dir)

    base = extract_feature_table(
        manifest=manifest,
        id_col="sample_id",
        avi_col="avi_path",
        flac_col="flac_path",
        sample_every=8,
        cache_path=args.artifacts_dir / "test_features_base.pkl",
        force=args.force_features,
        log_every=10,
    )

    deep = extract_deep_feature_table(
        manifest=manifest,
        id_col="sample_id",
        avi_col="avi_path",
        flac_col="flac_path",
        cache_path=args.artifacts_dir / "test_features_deep.pkl",
        force=args.force_features,
        log_every=10,
        device=args.device,
    )

    feats = base.merge(deep, on="sample_id", how="left").fillna(0.0)
    pred = predict_hierarchical_v2(bundle, feats.drop(columns=["sample_id"]))

    pred_df = pd.DataFrame(
        {
            "sample_id": feats["sample_id"].astype(str),
            "pred_label_code": pd.Series(pred["pred_label_code"]).astype(str).str.zfill(2),
            "p_defect": pd.Series(pred["p_defect"]).astype(float),
        }
    )

    exp_ids = [f"sample_{i:04d}" for i in range(1, args.expected_max_id + 1)]
    by_id = {r.sample_id: (r.pred_label_code, float(r.p_defect)) for r in pred_df.itertuples(index=False)}

    rows = []
    missing = []
    for sid in exp_ids:
        if sid in by_id:
            c, p = by_id[sid]
        else:
            missing.append(sid)
            c, p = "00", 0.12
        rows.append({"sample_id": sid, "pred_label_code": c, "p_defect": p})

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    print(f"Saved: {args.output}")
    print(f"Rows: {len(out)}")
    print(f"Frozen threshold used: {bundle['threshold']:.4f}")
    print(f"Frozen alpha_ovr used: {bundle['alpha_ovr']:.4f}")
    print(f"Missing source samples filled with fallback: {len(missing)}")
    if missing:
        print(", ".join(missing))


if __name__ == "__main__":
    main()
