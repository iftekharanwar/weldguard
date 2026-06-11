"""Stacking ensemble for pipeline_v3.

L0 models (per fold):
  - XGBClassifier
  - ExtraTreesClassifier
  - LGBMClassifier

L1 meta-learner:
  - LogisticRegression on OOF predictions from L0

Binary stacking → calibrated p_defect
Multi-class stacking → class probabilities
Coherent prediction logic ensures consistency.
"""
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
from sklearn.linear_model import LogisticRegression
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

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

from .config import (
    ET_PARAMS,
    GOOD_CODE,
    LGBM_BINARY_PARAMS,
    LGBM_MULTI_PARAMS,
    N_SPLITS,
    SEED,
    XGB_BINARY_PARAMS,
    XGB_MULTI_PARAMS,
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


def _build_binary_models(seed: int, scale_pos_weight: float) -> list[tuple[str, Any]]:
    """Build L0 binary classifiers."""
    models = []

    xgb = XGBClassifier(
        **XGB_BINARY_PARAMS,
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
    )
    models.append(("xgb", xgb))

    et = ExtraTreesClassifier(
        **ET_PARAMS,
        random_state=seed,
    )
    models.append(("et", et))

    if LGBMClassifier is not None:
        lgbm = LGBMClassifier(
            **LGBM_BINARY_PARAMS,
            is_unbalance=True,
            random_state=seed,
        )
        models.append(("lgbm", lgbm))

    return models


def _build_multi_models(seed: int, num_classes: int) -> list[tuple[str, Any]]:
    """Build L0 multiclass classifiers."""
    models = []

    xgb = XGBClassifier(
        **XGB_MULTI_PARAMS,
        num_class=num_classes,
        random_state=seed,
    )
    models.append(("xgb", xgb))

    et = ExtraTreesClassifier(
        **ET_PARAMS,
        random_state=seed,
    )
    models.append(("et", et))

    if LGBMClassifier is not None:
        lgbm = LGBMClassifier(
            **LGBM_MULTI_PARAMS,
            num_class=num_classes,
            random_state=seed,
        )
        models.append(("lgbm", lgbm))

    return models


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
    X = X_df.to_numpy(dtype=float)
    y_code = np.asarray(y_code, dtype=object)
    y_bin = (y_code != GOOD_CODE).astype(int)

    labels = sorted(pd.Series(y_code).astype(str).str.zfill(2).unique())
    label_to_int = {code: i for i, code in enumerate(labels)}
    int_to_label = {i: code for code, i in label_to_int.items()}
    y_multi = np.array([label_to_int[c] for c in y_code], dtype=int)

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    n = X.shape[0]
    n_classes = len(labels)
    n_l0 = 3 if LGBMClassifier is not None else 2

    # OOF arrays for L0 predictions
    oof_bin_l0 = np.zeros((n, n_l0), dtype=float)       # L0 binary probabilities
    oof_multi_l0 = np.zeros((n, n_l0 * n_classes), dtype=float)  # L0 multiclass probs
    fold_assign = np.full(n, -1, dtype=int)

    # Store per-fold models for final refitting
    fold_models_bin: list[list[tuple[str, Any]]] = []
    fold_models_multi: list[list[tuple[str, Any]]] = []

    print(f"\n  Stacking CV with {n_l0} L0 models, {n_splits} folds")
    print(f"  Features: {X.shape[1]}, Samples: {n}")

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y_bin, groups=groups), start=1):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_bin_tr = y_bin[tr_idx]
        y_mul_tr = y_multi[tr_idx]

        # ── Binary L0 models ──
        spw = float((len(y_bin_tr) - y_bin_tr.sum()) / max(y_bin_tr.sum(), 1))
        bin_models = _build_binary_models(seed + fold, scale_pos_weight=spw)
        for m_idx, (name, model) in enumerate(bin_models):
            model.fit(X_tr, y_bin_tr)
            p = model.predict_proba(X_va)[:, 1]
            oof_bin_l0[va_idx, m_idx] = p

        fold_models_bin.append(bin_models)

        # ── Multiclass L0 models ──
        local_classes = np.sort(np.unique(y_mul_tr))
        local_map = {g: i for i, g in enumerate(local_classes)}
        y_mul_tr_local = np.array([local_map[v] for v in y_mul_tr], dtype=int)

        multi_models = _build_multi_models(seed + 100 + fold, num_classes=len(local_classes))
        for m_idx, (name, model) in enumerate(multi_models):
            if name in ("xgb", "lgbm"):
                m_weights = compute_sample_weight("balanced", y_mul_tr_local)
                model.fit(X_tr, y_mul_tr_local, sample_weight=m_weights)
            else:
                model.fit(X_tr, y_mul_tr_local)

            p_local = model.predict_proba(X_va)
            p_global = np.zeros((len(va_idx), n_classes), dtype=float)
            p_global[:, local_classes] = p_local
            oof_multi_l0[va_idx, m_idx * n_classes: (m_idx + 1) * n_classes] = p_global

        fold_models_multi.append(multi_models)
        fold_assign[va_idx] = fold

        # Quick fold metric
        fold_p = oof_bin_l0[va_idx].mean(axis=1)
        fold_pred = (fold_p >= 0.5).astype(int)
        fold_f1 = f1_score(y_bin[va_idx], fold_pred, zero_division=0)
        print(f"  Fold {fold}/{n_splits}: n={len(va_idx)} binary_F1@0.5={fold_f1:.4f}")

    # ── L1 Meta-learner: Binary ──
    print("\n  Training L1 binary meta-learner...")
    meta_bin = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    meta_bin.fit(oof_bin_l0, y_bin)
    oof_p_raw = meta_bin.predict_proba(oof_bin_l0)[:, 1]

    # Calibrate
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(oof_p_raw, y_bin)
    oof_p_cal = calibrator.predict(oof_p_raw)

    # ── L1 Meta-learner: Multiclass ──
    print("  Training L1 multiclass meta-learner...")
    meta_multi = LogisticRegression(
        C=1.0, max_iter=1000, random_state=seed, solver="lbfgs",
    )
    meta_multi.fit(oof_multi_l0, y_multi)
    oof_multi_proba = meta_multi.predict_proba(oof_multi_l0)

    # ── Threshold optimization ──
    threshold = _optimize_threshold(y_bin, oof_p_cal)
    oof_pred_code = _coherent_codes(oof_p_cal, oof_multi_proba, threshold, int_to_label, good_code=GOOD_CODE)

    metrics = evaluate_predictions(y_code, y_bin, oof_p_cal, oof_pred_code)

    # ── Refit final L0 models on all data ──
    print("\n  Refitting final L0 models on all data...")
    spw_all = float((len(y_bin) - y_bin.sum()) / max(y_bin.sum(), 1))

    final_bin_models = _build_binary_models(seed + 1000, scale_pos_weight=spw_all)
    for name, model in final_bin_models:
        model.fit(X, y_bin)

    final_multi_models = _build_multi_models(seed + 2000, num_classes=n_classes)
    m_weights_all = compute_sample_weight("balanced", y_multi)
    for name, model in final_multi_models:
        if name in ("xgb", "lgbm"):
            model.fit(X, y_multi, sample_weight=m_weights_all)
        else:
            model.fit(X, y_multi)

    # Refit L1 on all OOF (this is legitimate since OOF predictions are already out-of-fold)
    # But for final prediction we need L0 predictions from the final models,
    # so we use the final L0 models + the L1 meta-learner trained on OOF
    # The L1 was already trained above on the full OOF predictions.

    bundle = {
        "version": "pipeline_v3_stacking",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_cols": feature_cols,
        "good_code": GOOD_CODE,
        "label_to_int": label_to_int,
        "int_to_label": int_to_label,
        "threshold": float(threshold),
        "calibrator": calibrator,
        "n_l0_models": n_l0,
        "n_classes": n_classes,
        "binary_l0_models": {name: model for name, model in final_bin_models},
        "multi_l0_models": {name: model for name, model in final_multi_models},
        "binary_meta": meta_bin,
        "multi_meta": meta_multi,
        "cv_metrics": metrics,
        "n_train_samples": int(n),
    }

    cv_result = CVResult(
        oof_p_defect_raw=oof_p_raw,
        oof_p_defect_cal=oof_p_cal,
        oof_multi_proba=oof_multi_proba,
        oof_pred_code=oof_pred_code,
        threshold=float(threshold),
        metrics=metrics,
        fold_assignments=fold_assign,
    )

    return bundle, cv_result


def predict_with_bundle(bundle: dict[str, Any], feature_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Predict using the stacking ensemble bundle."""
    feature_cols = bundle["feature_cols"]

    # Align features
    aligned = feature_df.copy()
    for col in feature_cols:
        if col not in aligned.columns:
            aligned[col] = 0.0
    X = aligned[feature_cols].fillna(0.0).to_numpy(dtype=float)

    n_classes = bundle["n_classes"]
    int_to_label = {int(k): str(v).zfill(2) for k, v in bundle["int_to_label"].items()}
    threshold = float(bundle["threshold"])
    good_code = str(bundle.get("good_code", GOOD_CODE)).zfill(2)

    # ── L0 binary predictions ──
    bin_models = bundle["binary_l0_models"]
    n_l0 = len(bin_models)
    l0_bin = np.zeros((X.shape[0], n_l0), dtype=float)
    for m_idx, (name, model) in enumerate(bin_models.items()):
        l0_bin[:, m_idx] = model.predict_proba(X)[:, 1]

    # L1 binary meta-learner
    meta_bin = bundle["binary_meta"]
    p_raw = meta_bin.predict_proba(l0_bin)[:, 1]

    # Calibrate
    calibrator = bundle["calibrator"]
    p_defect = calibrator.predict(p_raw)

    # ── L0 multiclass predictions ──
    multi_models = bundle["multi_l0_models"]
    l0_multi = np.zeros((X.shape[0], n_l0 * n_classes), dtype=float)
    for m_idx, (name, model) in enumerate(multi_models.items()):
        p_m = model.predict_proba(X)
        l0_multi[:, m_idx * n_classes: (m_idx + 1) * n_classes] = p_m

    # L1 multiclass meta-learner
    meta_multi = bundle["multi_meta"]
    multi_proba = meta_multi.predict_proba(l0_multi)

    # Coherent predictions
    pred_code = _coherent_codes(p_defect, multi_proba, threshold, int_to_label, good_code=good_code)
    pred_defect = (pred_code != good_code).astype(int)
    top_prob = np.max(multi_proba, axis=1)

    return {
        "p_defect": p_defect.astype(float),
        "pred_label_code": pred_code.astype(object),
        "pred_defect": pred_defect.astype(int),
        "type_confidence": top_prob.astype(float),
        "threshold": np.array([threshold] * len(pred_code), dtype=float),
        "multi_proba": multi_proba,
    }


def save_metrics_json(metrics: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
