from __future__ import annotations

import argparse

import pandas as pd

from .config import GOOD_CODE
from .modeling import evaluate_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate submission against ground truth")
    parser.add_argument("--pred", required=True, help="Prediction CSV with sample_id,pred_label_code,p_defect")
    parser.add_argument("--truth", required=True, help="Ground truth CSV with sample_id,true_label_code")
    parser.add_argument("--truth-col", default="true_label_code", help="Truth column name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    pred = pd.read_csv(args.pred)
    truth = pd.read_csv(args.truth)

    pred["pred_label_code"] = pred["pred_label_code"].astype(str).str.zfill(2)
    truth[args.truth_col] = truth[args.truth_col].astype(str).str.zfill(2)

    merged = truth.merge(pred, on="sample_id", how="inner")
    if merged.empty:
        raise RuntimeError("No matching sample_id rows between prediction and truth files")

    y_true_code = merged[args.truth_col].to_numpy()
    y_true_bin = (merged[args.truth_col] != GOOD_CODE).astype(int).to_numpy()
    p_defect = merged["p_defect"].astype(float).to_numpy()
    pred_code = merged["pred_label_code"].to_numpy()

    metrics = evaluate_predictions(y_true_code, y_true_bin, p_defect, pred_code)

    print("=" * 72)
    print("EVALUATION")
    print("=" * 72)
    print(f"Binary F1        : {metrics['binary_f1']:.4f}")
    print(f"Binary Precision : {metrics['binary_precision']:.4f}")
    print(f"Binary Recall    : {metrics['binary_recall']:.4f}")
    print(f"ROC-AUC          : {metrics['binary_roc_auc']:.4f}")
    print(f"PR-AUC           : {metrics['binary_pr_auc']:.4f}")
    print(f"Type Macro-F1    : {metrics['type_macro_f1']:.4f}")
    print(f"Type Weighted-F1 : {metrics['type_weighted_f1']:.4f}")
    print(f"Final Score      : {metrics['final_score']:.4f}")
    print(f"Confusion        : {metrics['binary_confusion']}")


if __name__ == "__main__":
    main()
