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
OVR_WEIGHTS = (0.60, 0.40)


@dataclass
class HierV2CVResult:
    threshold: float
    alpha_ovr: float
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


def _build_ovr(seed: int, spw: float) -> tuple[XGBClassifier, ExtraTreesClassifier]:
    xgb = XGBClassifier(
        n_estimators=520,
        max_depth=4,
        learning_rate=0.04,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.85,
        gamma=0.10,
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
        n_estimators=650,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=4,
    )
    return xgb, et


def _normalize_rows(a: np.ndarray) -> np.ndarray:
    s = np.clip(a.sum(axis=1, keepdims=True), 1e-12, None)
    return a / s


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


def _decode(p_def: np.ndarray, p_type: np.ndarray, threshold: float, defect_codes: list[str]) -> np.ndarray:
    top = np.argmax(p_type, axis=1)
    top_code = np.array([defect_codes[i] for i in top], dtype=object)
    return np.where(p_def >= threshold, top_code, GOOD_CODE)


def _optimize_alpha_threshold(
    y_true_code: np.ndarray,
    y_true_bin: np.ndarray,
    p_defect: np.ndarray,
    p_main: np.ndarray,
    p_ovr: np.ndarray,
    defect_codes: list[str],
) -> tuple[float, float]:
    best = (-1.0, 0.0, 0.5)
    for alpha in np.linspace(0.0, 0.8, 17):
        p_type = (1.0 - alpha) * p_main + alpha * p_ovr
        p_type = _normalize_rows(p_type)
        for thr in np.linspace(0.05, 0.95, 181):
            pred = _decode(p_defect, p_type, float(thr), defect_codes)
            m = evaluate_predictions(y_true_code, y_true_bin, p_defect, pred)
            score = m["final_score"]
            if score > best[0]:
                best = (score, float(alpha), float(thr))
    return best[1], best[2]


def train_hierarchical_v2_bundle(
    X_df: pd.DataFrame,
    y_code: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = SEED,
) -> tuple[dict[str, Any], HierV2CVResult]:
    X = X_df.to_numpy(dtype=float)
    y_code = np.asarray(y_code, dtype=object)
    y_bin = (y_code != GOOD_CODE).astype(int)

    defect_codes = sorted([c for c in pd.Series(y_code).astype(str).str.zfill(2).unique() if c != GOOD_CODE])
    code_to_idx = {c: i for i, c in enumerate(defect_codes)}
    n_types = len(defect_codes)

    n = len(X)
    oof_raw = np.zeros(n, dtype=float)
    oof_main = np.zeros((n, n_types), dtype=float)
    oof_ovr = np.zeros((n, n_types), dtype=float)
    fold_id = np.full(n, -1, dtype=int)

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y_bin, groups=groups), start=1):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_bin_tr = y_bin[tr_idx]
        y_code_tr = np.array([str(c).zfill(2) for c in y_code[tr_idx]], dtype=object)

        # Binary
        spw = float((len(y_bin_tr) - y_bin_tr.sum()) / max(y_bin_tr.sum(), 1))
        b_xgb, b_et = _build_binary(seed + fold, spw)
        b_xgb.fit(X_tr, y_bin_tr)
        b_et.fit(X_tr, y_bin_tr)
        p_raw = BINARY_WEIGHTS[0] * b_xgb.predict_proba(X_va)[:, 1] + BINARY_WEIGHTS[1] * b_et.predict_proba(X_va)[:, 1]

        # Defect-only training set for type heads.
        dmask = y_bin_tr == 1
        X_d = X_tr[dmask]
        y_d_code = y_code_tr[dmask]
        y_d_idx = np.array([code_to_idx[c] for c in y_d_code], dtype=int)

        # Main multiclass head
        t_xgb, t_et = _build_type(seed + 100 + fold, n_types)
        w_d = compute_sample_weight("balanced", y_d_idx)
        t_xgb.fit(X_d, y_d_idx, sample_weight=w_d)
        t_et.fit(X_d, y_d_idx)
        p_main = TYPE_WEIGHTS[0] * t_xgb.predict_proba(X_va) + TYPE_WEIGHTS[1] * t_et.predict_proba(X_va)

        # OVR head for each defect class.
        p_ovr = np.zeros((len(va_idx), n_types), dtype=float)
        for code, j in code_to_idx.items():
            y_ovr = (y_d_code == code).astype(int)
            spw_ovr = float((len(y_ovr) - y_ovr.sum()) / max(y_ovr.sum(), 1))
            o_xgb, o_et = _build_ovr(seed + 200 + fold + 17 * j, spw_ovr)
            o_xgb.fit(X_d, y_ovr)
            o_et.fit(X_d, y_ovr)
            p_c = OVR_WEIGHTS[0] * o_xgb.predict_proba(X_va)[:, 1] + OVR_WEIGHTS[1] * o_et.predict_proba(X_va)[:, 1]
            p_ovr[:, j] = p_c
        p_ovr = _normalize_rows(np.clip(p_ovr, 1e-10, None))

        oof_raw[va_idx] = p_raw
        oof_main[va_idx] = p_main
        oof_ovr[va_idx] = p_ovr
        fold_id[va_idx] = fold

        f1_fold = f1_score(y_bin[va_idx], (p_raw >= 0.5).astype(int), zero_division=0)
        print(f"  Fold {fold}/{n_splits}: n={len(va_idx)} binary_F1@0.5={f1_fold:.4f}")

    # Binary calibration on OOF.
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(oof_raw, y_bin)
    oof_p = calibrator.predict(oof_raw)

    # Training-only optimization of blend alpha + threshold.
    alpha_ovr, threshold = _optimize_alpha_threshold(
        y_true_code=np.array([str(c).zfill(2) for c in y_code], dtype=object),
        y_true_bin=y_bin,
        p_defect=oof_p,
        p_main=oof_main,
        p_ovr=oof_ovr,
        defect_codes=defect_codes,
    )

    oof_type = _normalize_rows((1.0 - alpha_ovr) * oof_main + alpha_ovr * oof_ovr)
    oof_pred = _decode(oof_p, oof_type, threshold, defect_codes)
    metrics = evaluate_predictions(np.array([str(c).zfill(2) for c in y_code], dtype=object), y_bin, oof_p, oof_pred)

    # Fit final models on all training data.
    spw_all = float((len(y_bin) - y_bin.sum()) / max(y_bin.sum(), 1))
    b_xgb_all, b_et_all = _build_binary(seed + 1000, spw_all)
    b_xgb_all.fit(X, y_bin)
    b_et_all.fit(X, y_bin)

    y_code_all = np.array([str(c).zfill(2) for c in y_code], dtype=object)
    dmask_all = y_bin == 1
    X_d_all = X[dmask_all]
    y_d_code_all = y_code_all[dmask_all]
    y_d_idx_all = np.array([code_to_idx[c] for c in y_d_code_all], dtype=int)

    t_xgb_all, t_et_all = _build_type(seed + 2000, n_types)
    w_all = compute_sample_weight("balanced", y_d_idx_all)
    t_xgb_all.fit(X_d_all, y_d_idx_all, sample_weight=w_all)
    t_et_all.fit(X_d_all, y_d_idx_all)

    ovr_models: dict[str, dict[str, Any]] = {}
    for code, j in code_to_idx.items():
        y_ovr = (y_d_code_all == code).astype(int)
        spw_ovr = float((len(y_ovr) - y_ovr.sum()) / max(y_ovr.sum(), 1))
        o_xgb, o_et = _build_ovr(seed + 3000 + 17 * j, spw_ovr)
        o_xgb.fit(X_d_all, y_ovr)
        o_et.fit(X_d_all, y_ovr)
        ovr_models[code] = {"xgb": o_xgb, "et": o_et}

    bundle = {
        "version": "hier_deep_v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_cols": list(X_df.columns),
        "good_code": GOOD_CODE,
        "defect_codes": defect_codes,
        "code_to_idx": code_to_idx,
        "threshold": float(threshold),
        "alpha_ovr": float(alpha_ovr),
        "calibrator": calibrator,
        "binary_weights": BINARY_WEIGHTS,
        "type_weights": TYPE_WEIGHTS,
        "ovr_weights": OVR_WEIGHTS,
        "binary_models": {"xgb": b_xgb_all, "et": b_et_all},
        "type_models": {"xgb": t_xgb_all, "et": t_et_all},
        "ovr_models": ovr_models,
        "cv_metrics": metrics,
        "n_train_samples": int(n),
    }

    cv_res = HierV2CVResult(
        threshold=float(threshold),
        alpha_ovr=float(alpha_ovr),
        metrics=metrics,
        oof_p_defect_raw=oof_raw,
        oof_p_defect=oof_p,
        oof_pred_code=oof_pred,
        fold_assignments=fold_id,
    )

    return bundle, cv_res


def predict_hierarchical_v2(bundle: dict[str, Any], feature_df: pd.DataFrame) -> dict[str, np.ndarray]:
    feature_cols = bundle["feature_cols"]
    X = feature_df.copy()
    for c in feature_cols:
        if c not in X.columns:
            X[c] = 0.0
    X = X[feature_cols].fillna(0.0).to_numpy(dtype=float)

    # Binary
    bw = bundle["binary_weights"]
    bm = bundle["binary_models"]
    p_raw = bw[0] * bm["xgb"].predict_proba(X)[:, 1] + bw[1] * bm["et"].predict_proba(X)[:, 1]
    p_def = bundle["calibrator"].predict(p_raw)

    # Main type
    tw = bundle["type_weights"]
    tm = bundle["type_models"]
    p_main = tw[0] * tm["xgb"].predict_proba(X) + tw[1] * tm["et"].predict_proba(X)

    # OVR type
    defect_codes = list(bundle["defect_codes"])
    p_ovr = np.zeros((len(X), len(defect_codes)), dtype=float)
    ow = bundle["ovr_weights"]
    for j, code in enumerate(defect_codes):
        om = bundle["ovr_models"][code]
        p_c = ow[0] * om["xgb"].predict_proba(X)[:, 1] + ow[1] * om["et"].predict_proba(X)[:, 1]
        p_ovr[:, j] = p_c
    p_ovr = _normalize_rows(np.clip(p_ovr, 1e-10, None))

    alpha = float(bundle["alpha_ovr"])
    p_type = _normalize_rows((1.0 - alpha) * p_main + alpha * p_ovr)

    threshold = float(bundle["threshold"])
    pred = _decode(p_def, p_type, threshold, defect_codes)

    return {
        "p_defect": p_def.astype(float),
        "pred_label_code": pred.astype(object),
        "threshold": np.array([threshold] * len(pred), dtype=float),
        "alpha_ovr": np.array([alpha] * len(pred), dtype=float),
        "type_proba": p_type,
    }


def save_metrics_json(metrics: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
