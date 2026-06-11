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

from .config import (
    BINARY_MODEL_WEIGHTS,
    GOOD_CODE,
    MULTI_MODEL_WEIGHTS,
    N_SPLITS,
    SEED,
)


@dataclass
class CVResult:
    oof_p_defect_raw: np.ndarray
    oof_p_defect_cal: np.ndarray
    oof_multi_proba: np.ndarray
    oof_pred_code: np.ndarray
    threshold: float
    metrics: dict[str, Any]
    fold_assignments: np.ndarray


def _build_binary_models(seed: int, scale_pos_weight: float) -> tuple[XGBClassifier, ExtraTreesClassifier]:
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
        scale_pos_weight=scale_pos_weight,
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


def _build_multi_models(seed: int, num_classes: int) -> tuple[XGBClassifier, ExtraTreesClassifier]:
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
        num_class=num_classes,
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


def _as_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=float)
    return np.asarray(X, dtype=float)


def _coherent_codes(
    p_defect: np.ndarray,
    multi_proba: np.ndarray,
    threshold: float,
    int_to_label: dict[int, str],
    good_code: str = GOOD_CODE,
) -> np.ndarray:
    pred_codes: list[str] = []
    top_idx = np.argsort(multi_proba, axis=1)[:, ::-1]

    for i in range(multi_proba.shape[0]):
        if p_defect[i] < threshold:
            pred_codes.append(good_code)
            continue

        raw = int_to_label[int(top_idx[i, 0])]
        if raw != good_code:
            pred_codes.append(raw)
            continue

        fallback = good_code
        for j in top_idx[i]:
            code = int_to_label[int(j)]
            if code != good_code:
                fallback = code
                break
        pred_codes.append(fallback)

    return np.array(pred_codes, dtype=object)


def _optimize_threshold(y_true_bin: np.ndarray, p_defect: np.ndarray) -> float:
    grid = np.linspace(0.05, 0.95, 181)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        f1 = f1_score(y_true_bin, (p_defect >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def _compute_binary_pr_auc(y_true: np.ndarray, p_defect: np.ndarray) -> float:
    prec, rec, _ = precision_recall_curve(y_true, p_defect)
    if len(prec) < 2:
        return 0.0
    # integral over recall in increasing order
    order = np.argsort(rec)
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(prec[order], rec[order]))
    return float(np.trapz(prec[order], rec[order]))


def evaluate_predictions(
    y_true_code: np.ndarray,
    y_true_bin: np.ndarray,
    p_defect: np.ndarray,
    pred_code: np.ndarray,
) -> dict[str, Any]:
    pred_bin = (pred_code != GOOD_CODE).astype(int)
    binary_f1 = float(f1_score(y_true_bin, pred_bin, zero_division=0))
    macro_f1 = float(f1_score(y_true_code, pred_code, average="macro", zero_division=0))
    final_score = 0.6 * binary_f1 + 0.4 * macro_f1

    cm = confusion_matrix(y_true_bin, pred_bin, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    roc_auc = float(roc_auc_score(y_true_bin, p_defect)) if len(np.unique(y_true_bin)) > 1 else 0.0
    pr_auc = _compute_binary_pr_auc(y_true_bin, p_defect)

    report = classification_report(y_true_code, pred_code, output_dict=True, zero_division=0)

    return {
        "binary_f1": binary_f1,
        "binary_precision": float(precision_score(y_true_bin, pred_bin, zero_division=0)),
        "binary_recall": float(recall_score(y_true_bin, pred_bin, zero_division=0)),
        "binary_roc_auc": roc_auc,
        "binary_pr_auc": pr_auc,
        "binary_confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "type_macro_f1": macro_f1,
        "type_weighted_f1": float(f1_score(y_true_code, pred_code, average="weighted", zero_division=0)),
        "final_score": float(final_score),
        "type_report": report,
    }


def cross_validate_and_fit(
    X_df: pd.DataFrame,
    y_code: np.ndarray,
    groups: np.ndarray,
    seed: int = SEED,
    n_splits: int = N_SPLITS,
) -> tuple[dict[str, Any], CVResult]:
    feature_cols = list(X_df.columns)
    X = _as_array(X_df).astype(float)
    y_code = np.asarray(y_code, dtype=object)
    y_bin = (y_code != GOOD_CODE).astype(int)

    labels = sorted(pd.Series(y_code).astype(str).str.zfill(2).unique())
    label_to_int = {code: i for i, code in enumerate(labels)}
    int_to_label = {i: code for code, i in label_to_int.items()}
    y_multi = np.array([label_to_int[c] for c in y_code], dtype=int)

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    n = X.shape[0]
    n_classes = len(labels)
    oof_bin_raw = np.zeros(n, dtype=float)
    oof_multi = np.zeros((n, n_classes), dtype=float)
    fold_assign = np.full(n, -1, dtype=int)

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y_bin, groups=groups), start=1):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_bin_tr, y_bin_va = y_bin[tr_idx], y_bin[va_idx]
        y_mul_tr = y_multi[tr_idx]

        spw = float((len(y_bin_tr) - y_bin_tr.sum()) / max(y_bin_tr.sum(), 1))
        b_xgb, b_et = _build_binary_models(seed + fold, scale_pos_weight=spw)
        b_xgb.fit(X_tr, y_bin_tr)
        b_et.fit(X_tr, y_bin_tr)

        p_bx = b_xgb.predict_proba(X_va)[:, 1]
        p_be = b_et.predict_proba(X_va)[:, 1]
        p_raw = BINARY_MODEL_WEIGHTS[0] * p_bx + BINARY_MODEL_WEIGHTS[1] * p_be

        # Some folds may miss rare classes. Train with fold-local contiguous IDs,
        # then expand probabilities back to global class space.
        local_classes = np.sort(np.unique(y_mul_tr))
        local_map = {g: i for i, g in enumerate(local_classes)}
        y_mul_tr_local = np.array([local_map[v] for v in y_mul_tr], dtype=int)

        m_xgb, m_et = _build_multi_models(seed + 100 + fold, num_classes=len(local_classes))
        m_weights = compute_sample_weight("balanced", y_mul_tr_local)
        m_xgb.fit(X_tr, y_mul_tr_local, sample_weight=m_weights)
        m_et.fit(X_tr, y_mul_tr_local)

        p_mx_local = m_xgb.predict_proba(X_va)
        p_me_local = m_et.predict_proba(X_va)
        p_mx = np.zeros((len(va_idx), n_classes), dtype=float)
        p_me = np.zeros((len(va_idx), n_classes), dtype=float)
        p_mx[:, local_classes] = p_mx_local
        p_me[:, local_classes] = p_me_local
        p_multi = MULTI_MODEL_WEIGHTS[0] * p_mx + MULTI_MODEL_WEIGHTS[1] * p_me

        oof_bin_raw[va_idx] = p_raw
        oof_multi[va_idx] = p_multi
        fold_assign[va_idx] = fold

        fold_pred_bin = (p_raw >= 0.5).astype(int)
        fold_f1 = f1_score(y_bin_va, fold_pred_bin, zero_division=0)
        print(f"  Fold {fold}/{n_splits}: n={len(va_idx)} binary_F1@0.5={fold_f1:.4f}")

    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(oof_bin_raw, y_bin)
    oof_bin_cal = calibrator.predict(oof_bin_raw)

    threshold = _optimize_threshold(y_bin, oof_bin_cal)
    oof_pred_code = _coherent_codes(oof_bin_cal, oof_multi, threshold, int_to_label, good_code=GOOD_CODE)

    metrics = evaluate_predictions(y_code, y_bin, oof_bin_cal, oof_pred_code)

    # Refit final models on all labeled data.
    spw_all = float((len(y_bin) - y_bin.sum()) / max(y_bin.sum(), 1))
    b_xgb_all, b_et_all = _build_binary_models(seed + 1000, scale_pos_weight=spw_all)
    b_xgb_all.fit(X, y_bin)
    b_et_all.fit(X, y_bin)

    m_xgb_all, m_et_all = _build_multi_models(seed + 2000, num_classes=n_classes)
    m_weights_all = compute_sample_weight("balanced", y_multi)
    m_xgb_all.fit(X, y_multi, sample_weight=m_weights_all)
    m_et_all.fit(X, y_multi)

    bundle = {
        "version": "industry_av_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_cols": feature_cols,
        "good_code": GOOD_CODE,
        "label_to_int": label_to_int,
        "int_to_label": int_to_label,
        "threshold": float(threshold),
        "binary_weights": tuple(float(x) for x in BINARY_MODEL_WEIGHTS),
        "multi_weights": tuple(float(x) for x in MULTI_MODEL_WEIGHTS),
        "calibrator": calibrator,
        "binary_models": {"xgb": b_xgb_all, "et": b_et_all},
        "multi_models": {"xgb": m_xgb_all, "et": m_et_all},
        "cv_metrics": metrics,
        "n_train_samples": int(n),
    }

    cv_result = CVResult(
        oof_p_defect_raw=oof_bin_raw,
        oof_p_defect_cal=oof_bin_cal,
        oof_multi_proba=oof_multi,
        oof_pred_code=oof_pred_code,
        threshold=float(threshold),
        metrics=metrics,
        fold_assignments=fold_assign,
    )

    return bundle, cv_result


def _align_features(feature_df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    aligned = feature_df.copy()
    for col in feature_cols:
        if col not in aligned.columns:
            aligned[col] = 0.0
    aligned = aligned[feature_cols].fillna(0.0)
    return aligned.to_numpy(dtype=float)


def predict_with_bundle(bundle: dict[str, Any], feature_df: pd.DataFrame) -> dict[str, np.ndarray]:
    feature_cols = bundle["feature_cols"]
    X = _align_features(feature_df, feature_cols)

    b_models = bundle["binary_models"]
    m_models = bundle["multi_models"]
    bw = bundle["binary_weights"]
    mw = bundle["multi_weights"]

    p_bx = b_models["xgb"].predict_proba(X)[:, 1]
    p_be = b_models["et"].predict_proba(X)[:, 1]
    p_raw = bw[0] * p_bx + bw[1] * p_be

    calibrator = bundle["calibrator"]
    p_defect = calibrator.predict(p_raw)

    p_mx = m_models["xgb"].predict_proba(X)
    p_me = m_models["et"].predict_proba(X)
    p_multi = mw[0] * p_mx + mw[1] * p_me

    int_to_label = {int(k): str(v).zfill(2) for k, v in bundle["int_to_label"].items()}
    threshold = float(bundle["threshold"])
    good_code = str(bundle.get("good_code", GOOD_CODE)).zfill(2)

    pred_code = _coherent_codes(p_defect, p_multi, threshold, int_to_label, good_code=good_code)
    pred_defect = (pred_code != good_code).astype(int)

    # Confidence for chosen defect type (or confidence of non-defect choice).
    top_prob = np.max(p_multi, axis=1)

    return {
        "p_defect": p_defect.astype(float),
        "pred_label_code": pred_code.astype(object),
        "pred_defect": pred_defect.astype(int),
        "type_confidence": top_prob.astype(float),
        "threshold": np.array([threshold] * len(pred_code), dtype=float),
        "multi_proba": p_multi,
    }


def save_metrics_json(metrics: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
