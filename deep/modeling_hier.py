from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import IsotonicRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .config import GOOD_CODE, SEED


BINARY_WEIGHTS = (0.62, 0.38)
TYPE_WEIGHTS = (0.60, 0.40)
CRATER_BLEND = 0.35


@dataclass
class HierCVResult:
    threshold: float
    metrics: dict[str, Any]
    oof_p_defect_raw: np.ndarray
    oof_p_defect: np.ndarray
    oof_pred_code: np.ndarray
    fold_assignments: np.ndarray


def _build_binary(seed: int, spw: float) -> tuple[XGBClassifier, ExtraTreesClassifier]:
    xgb = XGBClassifier(
        n_estimators=700,
        max_depth=5,
        learning_rate=0.035,
        min_child_weight=4,
        subsample=0.85,
        colsample_bytree=0.85,
        gamma=0.12,
        reg_alpha=0.25,
        reg_lambda=2.0,
        scale_pos_weight=spw,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=4,
        tree_method="hist",
    )
    et = ExtraTreesClassifier(
        n_estimators=900,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=4,
    )
    return xgb, et


def _build_type(seed: int, n_classes: int) -> tuple[XGBClassifier, ExtraTreesClassifier]:
    xgb = XGBClassifier(
        n_estimators=720,
        max_depth=5,
        learning_rate=0.035,
        min_child_weight=4,
        subsample=0.85,
        colsample_bytree=0.85,
        gamma=0.12,
        reg_alpha=0.25,
        reg_lambda=2.0,
        objective="multi:softprob",
        num_class=n_classes,
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=4,
        tree_method="hist",
    )
    et = ExtraTreesClassifier(
        n_estimators=900,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=4,
    )
    return xgb, et


def _build_crater(seed: int, spw: float) -> tuple[XGBClassifier, ExtraTreesClassifier]:
    xgb = XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.04,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.85,
        gamma=0.1,
        reg_alpha=0.2,
        reg_lambda=1.8,
        scale_pos_weight=spw,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=4,
        tree_method="hist",
    )
    et = ExtraTreesClassifier(
        n_estimators=600,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=4,
    )
    return xgb, et


def _compute_binary_pr_auc(y_true: np.ndarray, p_defect: np.ndarray) -> float:
    p, r, _ = precision_recall_curve(y_true, p_defect)
    if len(p) < 2:
        return 0.0
    order = np.argsort(r)
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(p[order], r[order]))
    return float(np.trapz(p[order], r[order]))


def evaluate_predictions(
    y_true_code: np.ndarray,
    y_true_bin: np.ndarray,
    p_defect: np.ndarray,
    pred_code: np.ndarray,
) -> dict[str, Any]:
    pred_bin = (pred_code != GOOD_CODE).astype(int)
    bin_f1 = float(f1_score(y_true_bin, pred_bin, zero_division=0))
    macro_f1 = float(f1_score(y_true_code, pred_code, average="macro", zero_division=0))
    final = 0.6 * bin_f1 + 0.4 * macro_f1

    cm = confusion_matrix(y_true_bin, pred_bin, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    roc_auc = float(roc_auc_score(y_true_bin, p_defect)) if len(np.unique(y_true_bin)) > 1 else 0.0
    pr_auc = _compute_binary_pr_auc(y_true_bin, p_defect)

    return {
        "binary_f1": bin_f1,
        "binary_precision": float(precision_score(y_true_bin, pred_bin, zero_division=0)),
        "binary_recall": float(recall_score(y_true_bin, pred_bin, zero_division=0)),
        "binary_roc_auc": roc_auc,
        "binary_pr_auc": pr_auc,
        "binary_confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "type_macro_f1": macro_f1,
        "type_weighted_f1": float(f1_score(y_true_code, pred_code, average="weighted", zero_division=0)),
        "final_score": float(final),
        "type_report": classification_report(y_true_code, pred_code, output_dict=True, zero_division=0),
    }


def _decode_predictions(
    p_defect: np.ndarray,
    p_type: np.ndarray,
    threshold: float,
    defect_codes: list[str],
) -> np.ndarray:
    idx = np.argmax(p_type, axis=1)
    top_code = np.array([defect_codes[i] for i in idx], dtype=object)
    pred = np.where(p_defect >= threshold, top_code, GOOD_CODE)
    return pred


def _optimize_threshold_for_final(
    y_true_code: np.ndarray,
    y_true_bin: np.ndarray,
    p_defect: np.ndarray,
    p_type: np.ndarray,
    defect_codes: list[str],
) -> float:
    best_t, best_score = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        pred = _decode_predictions(p_defect, p_type, float(t), defect_codes)
        m = evaluate_predictions(y_true_code, y_true_bin, p_defect, pred)
        if m["final_score"] > best_score:
            best_score = m["final_score"]
            best_t = float(t)
    return best_t


def train_hierarchical_bundle(
    X_df: pd.DataFrame,
    y_code: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = SEED,
) -> tuple[dict[str, Any], HierCVResult]:
    X = X_df.to_numpy(dtype=float)
    y_code = np.asarray(y_code, dtype=object)
    y_bin = (y_code != GOOD_CODE).astype(int)

    defect_codes = sorted([c for c in pd.Series(y_code).astype(str).str.zfill(2).unique() if c != GOOD_CODE])
    code_to_idx = {c: i for i, c in enumerate(defect_codes)}

    n = len(X)
    n_types = len(defect_codes)

    oof_p_raw = np.zeros(n, dtype=float)
    oof_p_type = np.zeros((n, n_types), dtype=float)
    fold_id = np.full(n, -1, dtype=int)

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y_bin, groups=groups), start=1):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_bin_tr = y_bin[tr_idx]
        y_code_tr = y_code[tr_idx]

        # Binary models
        spw = float((len(y_bin_tr) - y_bin_tr.sum()) / max(y_bin_tr.sum(), 1))
        b_xgb, b_et = _build_binary(seed + fold, spw=spw)
        b_xgb.fit(X_tr, y_bin_tr)
        b_et.fit(X_tr, y_bin_tr)
        p_raw = BINARY_WEIGHTS[0] * b_xgb.predict_proba(X_va)[:, 1] + BINARY_WEIGHTS[1] * b_et.predict_proba(X_va)[:, 1]

        # Defect-type models trained only on defect rows.
        dmask = y_bin_tr == 1
        X_tr_d = X_tr[dmask]
        y_tr_d = np.array([code_to_idx[str(c).zfill(2)] for c in y_code_tr[dmask]], dtype=int)

        t_xgb, t_et = _build_type(seed + 100 + fold, n_classes=n_types)
        w_d = compute_sample_weight("balanced", y_tr_d)
        t_xgb.fit(X_tr_d, y_tr_d, sample_weight=w_d)
        t_et.fit(X_tr_d, y_tr_d)

        p_type = TYPE_WEIGHTS[0] * t_xgb.predict_proba(X_va) + TYPE_WEIGHTS[1] * t_et.predict_proba(X_va)

        # Crater cracks one-vs-rest booster.
        crater_code = "11"
        y_cr_tr = (np.array([str(c).zfill(2) for c in y_code_tr]) == crater_code).astype(int)
        spw_c = float((len(y_cr_tr) - y_cr_tr.sum()) / max(y_cr_tr.sum(), 1))
        c_xgb, c_et = _build_crater(seed + 200 + fold, spw=spw_c)
        c_xgb.fit(X_tr, y_cr_tr)
        c_et.fit(X_tr, y_cr_tr)
        p_cr = 0.65 * c_xgb.predict_proba(X_va)[:, 1] + 0.35 * c_et.predict_proba(X_va)[:, 1]

        crater_idx = code_to_idx.get(crater_code)
        if crater_idx is not None:
            p_type[:, crater_idx] = (1.0 - CRATER_BLEND) * p_type[:, crater_idx] + CRATER_BLEND * p_cr
            p_type = p_type / np.clip(p_type.sum(axis=1, keepdims=True), 1e-8, None)

        oof_p_raw[va_idx] = p_raw
        oof_p_type[va_idx] = p_type
        fold_id[va_idx] = fold

        f1_fold = f1_score(y_bin[va_idx], (p_raw >= 0.5).astype(int), zero_division=0)
        print(f"  Fold {fold}/{n_splits}: n={len(va_idx)} binary_F1@0.5={f1_fold:.4f}")

    # Calibrate binary on OOF only.
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(oof_p_raw, y_bin)
    oof_p = calibrator.predict(oof_p_raw)

    # Freeze threshold from OOF training objective (final score), not test.
    threshold = _optimize_threshold_for_final(y_code, y_bin, oof_p, oof_p_type, defect_codes)
    oof_pred = _decode_predictions(oof_p, oof_p_type, threshold, defect_codes)
    metrics = evaluate_predictions(y_code, y_bin, oof_p, oof_pred)

    # Fit final models on all data.
    spw_all = float((len(y_bin) - y_bin.sum()) / max(y_bin.sum(), 1))
    b_xgb_all, b_et_all = _build_binary(seed + 1000, spw=spw_all)
    b_xgb_all.fit(X, y_bin)
    b_et_all.fit(X, y_bin)

    dmask_all = y_bin == 1
    X_d_all = X[dmask_all]
    y_d_all = np.array([code_to_idx[str(c).zfill(2)] for c in y_code[dmask_all]], dtype=int)

    t_xgb_all, t_et_all = _build_type(seed + 2000, n_classes=n_types)
    w_all = compute_sample_weight("balanced", y_d_all)
    t_xgb_all.fit(X_d_all, y_d_all, sample_weight=w_all)
    t_et_all.fit(X_d_all, y_d_all)

    y_cr_all = (pd.Series(y_code).astype(str).str.zfill(2).to_numpy() == "11").astype(int)
    spw_c_all = float((len(y_cr_all) - y_cr_all.sum()) / max(y_cr_all.sum(), 1))
    c_xgb_all, c_et_all = _build_crater(seed + 3000, spw=spw_c_all)
    c_xgb_all.fit(X, y_cr_all)
    c_et_all.fit(X, y_cr_all)

    bundle = {
        "version": "hier_deep_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_cols": list(X_df.columns),
        "good_code": GOOD_CODE,
        "defect_codes": defect_codes,
        "code_to_idx": code_to_idx,
        "threshold": float(threshold),
        "calibrator": calibrator,
        "binary_weights": BINARY_WEIGHTS,
        "type_weights": TYPE_WEIGHTS,
        "crater_blend": float(CRATER_BLEND),
        "binary_models": {"xgb": b_xgb_all, "et": b_et_all},
        "type_models": {"xgb": t_xgb_all, "et": t_et_all},
        "crater_models": {"xgb": c_xgb_all, "et": c_et_all},
        "cv_metrics": metrics,
        "n_train_samples": int(n),
    }

    cv_res = HierCVResult(
        threshold=float(threshold),
        metrics=metrics,
        oof_p_defect_raw=oof_p_raw,
        oof_p_defect=oof_p,
        oof_pred_code=oof_pred,
        fold_assignments=fold_id,
    )

    return bundle, cv_res


def predict_hierarchical(bundle: dict[str, Any], feature_df: pd.DataFrame) -> dict[str, np.ndarray]:
    feature_cols = bundle["feature_cols"]
    X = feature_df.copy()
    for c in feature_cols:
        if c not in X.columns:
            X[c] = 0.0
    X = X[feature_cols].fillna(0.0).to_numpy(dtype=float)

    bw = bundle["binary_weights"]
    bm = bundle["binary_models"]
    p_raw = bw[0] * bm["xgb"].predict_proba(X)[:, 1] + bw[1] * bm["et"].predict_proba(X)[:, 1]
    p_def = bundle["calibrator"].predict(p_raw)

    tw = bundle["type_weights"]
    tm = bundle["type_models"]
    p_type = tw[0] * tm["xgb"].predict_proba(X) + tw[1] * tm["et"].predict_proba(X)

    # Crater adjustment
    cm = bundle["crater_models"]
    p_cr = 0.65 * cm["xgb"].predict_proba(X)[:, 1] + 0.35 * cm["et"].predict_proba(X)[:, 1]
    defect_codes = list(bundle["defect_codes"])
    crater_idx = defect_codes.index("11") if "11" in defect_codes else None
    if crater_idx is not None:
        alpha = float(bundle.get("crater_blend", CRATER_BLEND))
        p_type[:, crater_idx] = (1.0 - alpha) * p_type[:, crater_idx] + alpha * p_cr
        p_type = p_type / np.clip(p_type.sum(axis=1, keepdims=True), 1e-8, None)

    threshold = float(bundle["threshold"])
    pred = _decode_predictions(p_def, p_type, threshold, defect_codes)

    return {
        "p_defect": p_def.astype(float),
        "pred_label_code": pred.astype(object),
        "threshold": np.array([threshold] * len(pred), dtype=float),
        "type_proba": p_type,
    }


def save_metrics_json(metrics: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
