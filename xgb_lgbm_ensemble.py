"""
XGBoost + LightGBM Ensemble — Fraud Detection Style
====================================================
Mirrors the M&T Bank setup: extreme class imbalance, soft-voting ensemble,
isotonic calibration, and cost-based threshold optimization.

Structure:
  1. Simulate imbalanced transaction data (0.5% fraud)
  2. Train XGBoost and LightGBM separately (each with class weighting)
  3. Combine via weighted soft voting (average of predicted probabilities)
  4. Calibrate the ensemble with isotonic regression
  5. Pick the decision threshold by minimizing expected business cost
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, classification_report
import xgboost as xgb
import lightgbm as lgb

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. Data — 0.5% fraud rate, behavioral-style features
# ---------------------------------------------------------------------------
X, y = make_classification(
    n_samples=200_000,
    n_features=30,
    n_informative=12,
    n_redundant=6,
    weights=[0.995, 0.005],      # 0.5% fraud — extreme imbalance
    flip_y=0.002,                # small label noise, like real fraud labels
    class_sep=0.8,
    random_state=RANDOM_STATE,
)
feature_names = [f"feat_{i}" for i in range(X.shape[1])]
X = pd.DataFrame(X, columns=feature_names)

# Three-way split: train / calibration / test
# Calibration must be done on data the models never saw, otherwise the
# calibrator just memorizes overfit training scores.
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE
)
X_cal, X_test, y_cal, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=RANDOM_STATE
)

# scale_pos_weight = (# negatives / # positives) — standard way to weight
# the minority class in gradient boosting instead of resampling.
spw = (y_train == 0).sum() / (y_train == 1).sum()
print(f"scale_pos_weight = {spw:.1f}")

# ---------------------------------------------------------------------------
# 2. Train the two base models
# ---------------------------------------------------------------------------
xgb_model = xgb.XGBClassifier(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.08,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=spw,
    eval_metric="auc",
    early_stopping_rounds=30,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
xgb_model.fit(X_train, y_train, eval_set=[(X_cal, y_cal)], verbose=False)

lgb_model = lgb.LGBMClassifier(
    n_estimators=400,
    num_leaves=31,               # LightGBM grows leaf-wise; num_leaves is the
    max_depth=-1,                # primary complexity control, not max_depth
    learning_rate=0.08,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=spw,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=-1,
)
lgb_model.fit(
    X_train, y_train,
    eval_set=[(X_cal, y_cal)],
    eval_metric="auc",
    callbacks=[lgb.early_stopping(30, verbose=False)],
)

# ---------------------------------------------------------------------------
# 3. Soft-voting ensemble (weighted average of probabilities)
# ---------------------------------------------------------------------------
def ensemble_proba(X_, w_xgb=0.5, w_lgb=0.5):
    p_xgb = xgb_model.predict_proba(X_)[:, 1]
    p_lgb = lgb_model.predict_proba(X_)[:, 1]
    return w_xgb * p_xgb + w_lgb * p_lgb

# Tune the blend weight on the calibration set (search 0 → 1)
best_w, best_auc = 0.5, 0.0
for w in np.linspace(0, 1, 21):
    auc = roc_auc_score(y_cal, ensemble_proba(X_cal, w, 1 - w))
    if auc > best_auc:
        best_w, best_auc = w, auc
print(f"Best blend: {best_w:.2f} XGB / {1 - best_w:.2f} LGBM (cal AUC {best_auc:.4f})")

# ---------------------------------------------------------------------------
# 4. Isotonic calibration on held-out calibration set
# ---------------------------------------------------------------------------
raw_cal = ensemble_proba(X_cal, best_w, 1 - best_w)
iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(raw_cal, y_cal)

raw_test = ensemble_proba(X_test, best_w, 1 - best_w)
cal_test = iso.predict(raw_test)

# ---------------------------------------------------------------------------
# 5. Cost-based threshold optimization
#    fraud missed ≈ $500 loss, false positive ≈ $50 investigation cost
# ---------------------------------------------------------------------------
COST_FN, COST_FP = 500, 50

def expected_cost(threshold, p, y_true):
    pred = (p >= threshold).astype(int)
    fn = ((pred == 0) & (y_true == 1)).sum()
    fp = ((pred == 1) & (y_true == 0)).sum()
    return fn * COST_FN + fp * COST_FP

# Optimize on calibration scores, evaluate on test
cal_scores = iso.predict(raw_cal)
thresholds = np.linspace(0.01, 0.5, 100)
costs = [expected_cost(t, cal_scores, y_cal) for t in thresholds]
best_t = thresholds[int(np.argmin(costs))]

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
print("\n================ TEST SET RESULTS ================")
print(f"XGBoost alone      AUROC: {roc_auc_score(y_test, xgb_model.predict_proba(X_test)[:, 1]):.4f}")
print(f"LightGBM alone     AUROC: {roc_auc_score(y_test, lgb_model.predict_proba(X_test)[:, 1]):.4f}")
print(f"Ensemble (raw)     AUROC: {roc_auc_score(y_test, raw_test):.4f}")
print(f"Ensemble (calib.)  AUROC: {roc_auc_score(y_test, cal_test):.4f}")
print(f"\nBrier score raw vs calibrated: "
      f"{brier_score_loss(y_test, raw_test):.5f} -> {brier_score_loss(y_test, cal_test):.5f}")
print(f"\nCost-optimal threshold: {best_t:.3f}")
print(f"Expected cost at 0.5 threshold: ${expected_cost(0.5, cal_test, y_test):,}")
print(f"Expected cost at optimal:       ${expected_cost(best_t, cal_test, y_test):,}")
print("\nClassification report at optimal threshold:")
print(classification_report(y_test, (cal_test >= best_t).astype(int), digits=3))
